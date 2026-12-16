"""Read a pooled filter as a selection of physical rows in a retained Decode."""
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas

from merlin.util import barcodedb, compactbarcodes, thresholdcache


_METRICS = ('mean_intensity', 'min_distance', 'area')
_LABELS = ('z', 'unique_id')


def _revision(source):
    stamp = thresholdcache.stamp(source)
    if stamp is None:
        raise FileNotFoundError(
            f'Cannot read Decode table {source}. Reference filters require the original table.')
    return stamp


def _publish(path, header, keep):
    """A partial write must never look like a valid empty field."""
    data = (json.dumps(header, sort_keys=True, allow_nan=False).encode() + b'\n'
            + np.packbits(keep, bitorder='little').tobytes())
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(hashlib.sha256(data).digest())
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _read(path, expected):
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f'Missing barcode selection {path}. Rerun the filter.') from exc
    if hashlib.sha256(raw[32:]).digest() != raw[:32]:
        raise ValueError(f'Corrupt barcode selection in {path}. Rerun the filter.')
    line, bits = raw[32:].split(b'\n', 1)
    header = json.loads(line)
    if any(header.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Stale or mismatched barcode selection in {path}. Rerun the filter.')
    n = header['rows']
    if n < 0 or (n + 7) // 8 != len(bits):
        raise ValueError(f'Invalid selection length in {path}')
    keep = np.unpackbits(np.frombuffer(bits, np.uint8), bitorder='little', count=n).view(bool)
    if np.count_nonzero(keep) != header['kept']:
        raise ValueError(f'Invalid selection count in {path}')
    return keep


class ReferenceBarcodeDB(barcodedb.PyTablesBarcodeDB):
    """One bit per source row. All barcode values and indexes come from Decode."""

    def _path(self, fov):
        return Path(self._dataSet._analysis_result_save_path(
            'barcode_data', self._analysisTask, fov, 'barcodes', '.bits'))

    @cached_property
    def _source(self):
        task = self._dataSet.load_analysis_task(self._analysisTask.parameters['decode_task'])
        source = task.get_barcode_database()
        if type(source) is not barcodedb.PyTablesBarcodeDB:
            raise ValueError('Reference filtering requires native Decode barcode tables')
        return source

    def _source_path(self, fov):
        return self._dataSet._analysis_result_save_path(
            'barcode_data', self._source._analysisTask, fov, 'barcodes', '.h5')

    def _header(self, fov, stamp):
        p = self._analysisTask.parameters
        return dict(version=1, fov=int(fov), stamp=stamp, decode=p['decode_task'],
                    task=self._analysisTask.get_analysis_name(), adaptive=p['adaptive_task'],
                    target=float(p['misidentification_rate']))

    def empty_database(self, fov=None):
        for field in self._dataSet.get_fovs() if fov is None else [fov]:
            self._path(field).unlink(missing_ok=True)

    def write_barcodes(self, *args, **kwargs):
        raise TypeError('Reference filters are read-only. Use copied output to write barcode rows.')

    def write_selection(self, fov, select, cutoff, labels=False):
        """Stream the decision columns, retaining only labels needed for preview images."""
        source = self._source_path(fov)
        stamp = _revision(source)
        with pandas.HDFStore(source, 'r') as store:
            if compactbarcodes.ROOT in store:
                n = compactbarcodes.CompactTable(store).nrows
            elif 'barcodes' in store and store.get_storer('barcodes').is_table:
                table = store.get_storer('barcodes').table
                sample = store.select('barcodes', start=0, stop=1)
                if (not barcodedb._numeric_barcodes(sample, {})
                        or barcodedb._record_layout(table, sample, {}) is None):
                    raise ValueError('Reference filtering requires numeric Decode records')
                n = int(table.nrows)
            else:
                raise ValueError('Reference filtering requires a Decode barcode table')

        keep = np.empty(n, dtype=bool)
        offset = 0
        selected = {c: [] for c in _LABELS} if labels else {}
        for block in self._source.iter_barcode_columns(fov, _METRICS + tuple(selected)):
            mask = np.asarray(select(*(block[c] for c in _METRICS)))
            if mask.dtype != np.bool_ or mask.shape != block['area'].shape:
                raise ValueError('Expected one boolean per Decode row')
            keep[offset:offset + len(mask)] = mask
            offset += len(mask)
            for c, parts in selected.items():
                parts.append(block[c][mask])
        if offset != n or _revision(source) != stamp:
            raise ValueError('Decode table changed during filtering. Rerun the filter.')
        header = self._header(fov, stamp)
        header.update(rows=n, kept=int(np.count_nonzero(keep)), cutoff=float(cutoff))
        _publish(self._path(fov), header, keep)
        if labels:
            return pandas.DataFrame({c: np.concatenate(parts) if parts else []
                                     for c, parts in selected.items()})

    def _selection(self, fov):
        source = self._source_path(fov)
        stamp = _revision(source)
        keep = _read(self._path(fov), self._header(fov, stamp))
        return source, stamp, keep

    def get_barcodes(self, fov=None, columnList=None, chunkSize=None):
        if fov is None:
            return pandas.concat([self.get_barcodes(f, columnList)
                                  for f in self._dataSet.get_fovs()], sort=False)
        source, stamp, keep = self._selection(fov)
        with pandas.HDFStore(source, 'r') as store:
            if compactbarcodes.ROOT in store:
                table = compactbarcodes.CompactTable(store)
                if table.nrows != len(keep):
                    raise ValueError('Decode row count does not match the selection')
                frame = table.frame(columns=columnList, mask=keep)
            else:
                frame = None

        if frame is None:
            # Use the fast numeric reader. Row labels can repeat across planes.
            offset = 0

            def take(area):
                nonlocal offset
                start = offset
                offset += len(area)
                return keep[start:offset]

            frame = self._source.get_selected_barcodes(fov, ('area',), take)
            if frame is None or offset != len(keep):
                raise ValueError('Decode table does not match the selection')
            if columnList is not None:
                frame = frame[list(columnList)]
        if _revision(source) != stamp:
            raise ValueError('Decode table changed while reading a selection')
        return frame

    def iter_barcode_columns(self, fov, columns, chunk_size=131072):
        columns = tuple(columns)
        if not columns:
            raise ValueError('At least one column is required')
        source, stamp, keep = self._selection(fov)
        offset = 0
        for block in self._source.iter_barcode_columns(fov, columns, chunk_size):
            n = len(block[columns[0]])
            mask = keep[offset:offset + n]
            offset += n
            if mask.any():
                yield {c: values[mask] for c, values in block.items()}
        if offset != len(keep) or _revision(source) != stamp:
            raise ValueError('Decode table changed while reading a selection')

    def get_selected_barcodes(self, fov, columns, select, chunk_size=16384):
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive')
        frame = self.get_barcodes(fov)
        if not columns or not all(c in frame for c in columns):
            return None
        keep = np.empty(len(frame), bool)
        for start in range(0, len(frame), chunk_size):
            chunk = frame.iloc[start:start + chunk_size]
            mask = np.asarray(select(*(chunk[c].to_numpy() for c in columns)))
            if mask.dtype != np.bool_ or mask.shape != (len(chunk),):
                raise ValueError('Expected one boolean per selected row')
            keep[start:start + len(mask)] = mask
        return frame.iloc[keep]
