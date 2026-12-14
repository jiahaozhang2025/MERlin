"""Optional, disposable four-column copy for pooled threshold fitting.

The wide pandas barcode table is authoritative. The companion is useful only
when produced during the original write, never by a later scan of that table.
"""
import logging
import os

import numpy as np
import tables


_DTYPE = np.dtype([('barcode_id', 'u2'), ('area', 'u2'),
                   ('mean_intensity', 'f4'), ('min_distance', 'f4')])
_ERRORS = (OSError, tables.HDF5ExtError, tables.NoSuchNodeError,
           AttributeError, ValueError, TypeError)
_LOG = logging.getLogger(__name__)


def stamp(path):
    """Reject replaced, moved or modified sources, including same-size rewrites."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return '%d:%d:%d:%d:%d' % (stat.st_dev, stat.st_ino, stat.st_size,
                               stat.st_mtime_ns, stat.st_ctime_ns)


def discard(path):
    try:
        os.remove(path + '.threshold')
    except FileNotFoundError:
        pass
    except OSError as exc:
        _LOG.warning('Could not remove threshold cache for %s: %s', path, exc)


def _matches(table, source, rows):
    return (source is not None and table.nrows == rows and table.dtype == _DTYPE
            and table.attrs.source == source)


def append(path, previous, total, frame):
    """Publish the new source stamp only after all cached records are flushed."""
    start = total - len(frame)
    source = stamp(path)
    if source is None or not all(c in frame for c in _DTYPE.names):
        return
    try:
        with tables.open_file(path + '.threshold', 'r+' if start else 'w') as f:
            if start:
                table = f.root.inputs
                if not _matches(table, previous, start):
                    return
            else:
                filters = tables.Filters(complevel=1, complib='blosc:lz4', fletcher32=True)
                table = f.create_table('/', 'inputs', _DTYPE, filters=filters,
                                       expectedrows=len(frame))
            for offset in range(0, len(frame), 131072):
                records = np.empty(min(131072, len(frame) - offset), dtype=_DTYPE)
                for c in _DTYPE.names:
                    records[c] = frame[c].iloc[offset:offset + len(records)].to_numpy()
                table.append(records)
            table.flush()
            table.attrs.source = source
    except FileNotFoundError:
        # Resuming a decode that has no cache for the earlier planes.
        return
    except _ERRORS as exc:
        _LOG.warning('Skipping threshold cache for %s: %s', path, exc)


def blocks(path, rows, columns, chunk_size):
    """Yield verified chunks. On a miss the caller continues from the wide table."""
    if not columns or not set(columns).issubset(_DTYPE.names):
        return
    try:
        with tables.open_file(path + '.threshold', 'r') as f:
            table = f.root.inputs
            if not _matches(table, stamp(path), rows):
                return
            for start in range(0, rows, chunk_size):
                yield table.read(start, min(rows, start + chunk_size))
    except FileNotFoundError:
        return
    except _ERRORS as exc:
        _LOG.warning('Reading original barcodes after cache failure for %s: %s',
                     path, exc)
