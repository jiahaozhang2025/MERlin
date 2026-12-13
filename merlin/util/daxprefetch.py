"""Bounded DAX read-ahead for sequential row-strip decoding."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from merlin.util import dataportal, imagereader


class _FileStream:
    """One reader, one outstanding plane and only one worker per file."""

    def __init__(self, dataset, path):
        self.dataset = dataset
        self.path = path
        self.channels = []
        self.reader = None
        self.future = None

    def read(self, frames):
        # Open on the I/O worker so metadata latency overlaps across files.
        if self.reader is None:
            portal = self.dataset.rawDataPortal.open_file(self.path)
            try:
                self.reader = imagereader.infer_reader(portal)
            except BaseException:
                portal.close()
                raise
        return {channel: self.dataset._orient_image(self.reader.load_frame(frame))
                for frame, channel in frames}

    def submit(self, pool, org, positions, index):
        self.index = index
        self.future = None
        if index < len(positions):
            # Resolve pandas metadata on the calling thread. Read only the
            # requested frames, in file order even when the bits are reversed.
            frames = sorted((int(org.get_image_frame_index(c, positions[index])), c)
                            for c in self.channels)
            self.future = pool.submit(self.read, frames)


@contextmanager
def prefetch(task, fov, z_indexes, workers):
    """Yield a get_raw_image replacement for one serial traversal of this FOV.

    A file advances as soon as its last channel is consumed. The sum of
    queued and ready images is bounded by one raw plane across all files.
    No reader or image is cached across FOVs.
    """
    dataset = task.dataSet
    positions = [dataset.z_index_to_position(z) for z in z_indexes]
    if not positions or not isinstance(dataset.rawDataPortal, dataportal.LocalDataPortal):
        yield dataset.get_raw_image
        return

    org = dataset.get_data_organization()
    streams = {}
    by_channel = {}
    for bit in task.get_codebook().get_bit_names():
        channel = org.get_data_channel_for_bit(bit)
        path = org.get_image_filename(channel, fov)
        if channel in by_channel or not str(path).endswith('.dax'):
            yield dataset.get_raw_image
            return
        if path not in streams:
            streams[path] = _FileStream(dataset, path)
        stream = streams[path]
        by_channel[channel] = stream
        stream.channels.append(channel)

    def take(channel, requested_fov, z_position):
        stream = by_channel[channel]
        if (requested_fov != fov or stream.future is None
                or positions[stream.index] != z_position):
            raise ValueError("Out-of-order raw image request")
        images = stream.future.result()
        image = images.pop(channel)
        if not images:
            stream.submit(pool, org, positions, stream.index + 1)
        return image

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='merlin-dax')
    try:
        for stream in streams.values():
            stream.submit(pool, org, positions, 0)
        yield take
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for stream in streams.values():
            stream.future = None
            if stream.reader is not None:
                stream.reader.close()
