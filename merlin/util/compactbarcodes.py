"""Optional columnar HDF5 storage for numeric barcode batches.

Each committed part is one append, usually one z plane. Constant columns
are scalar arrays and a unit-step RangeIndex only needs its starting value.
Names and dtypes live in the schema, so no user string becomes an HDF5 path.
"""
import json

import numpy as np
import pandas
import tables

from merlin.util import tracepack


ROOT = 'merlin_barcodes'
_UNIFORM = {'fov', 'z', 'global_z', 'cell_index'}
EXTRA_SUMMARIES = {'max_intensity', 'mean_distance'}
_AXES = {'global_x': 'x', 'global_y': 'y'}


def _schema(root):
    schema = json.loads(root._v_attrs.schema)
    if schema[0] in (1, 2):
        # The original versions had separate compact and packed schemas.
        return (*schema, schema[0] == 2)
    if schema[0] == 3:
        return tuple(schema)
    raise ValueError('Unsupported compact barcode schema')


def _project(local, scale, offset):
    # SimpleGlobalAlignment multiplies float32 coefficients and centroids
    # in float64 before the barcode database rounds the result to float32.
    result = np.multiply(local, scale, dtype=np.float64)
    result += offset
    return result.astype(np.float32)


def _matches(local, values, transform):
    # Keep the scratch arrays small. Fall back even for a one-bit difference.
    for start in range(0, len(values), 65536):
        sl = slice(start, start + 65536)
        predicted = _project(local[sl], *transform)
        if not np.array_equal(predicted.view('u4'), values[sl].view('u4')):
            return False
    return True


def _write_array(group, key, values, filters):
    # A fixed upper bound keeps projections inexpensive even on wide FOVs.
    h5 = group._v_file
    node = h5.create_carray(group, key, atom=tables.Atom.from_dtype(values.dtype),
                            shape=values.shape, chunkshape=(min(len(values), 65536),),
                            filters=filters)
    node[:] = values


def append(store, frame, types, complib, level, packed=False,
           summary='filter', transform=None, deferred=False):
    """Publish a complete part only after writing all its columns."""
    if frame.index.name is not None and not isinstance(frame.index.name, str):
        raise ValueError('Compact barcode tables require a string or unnamed index')
    if summary not in ('filter', 'full'):
        raise ValueError('barcode_summary must be filter or full')
    h5 = store.get_node('/')._v_file
    version = 3
    omit = EXTRA_SUMMARIES if summary == 'filter' else set()
    if ROOT in store:
        version, _, existing, packed = _schema(store.get_node(ROOT))
        omit = EXTRA_SUMMARIES.difference(dict(existing))
    fields = [(name, np.dtype(types.get(name, dtype)).str)
              for name, dtype in frame.dtypes.items() if name not in omit]
    if deferred:
        # Restore the same logical order as an eager Decode. The two
        # coordinates are virtual columns, with no temporary arrays.
        if (version != 3 or transform is None or not _AXES.keys().isdisjoint(frame)
                or not {'x', 'y', 'global_z'}.issubset(frame)):
            raise ValueError('Invalid deferred barcode coordinates')
        after_z = [name for name, _ in fields].index('global_z') + 1
        fields[after_z:after_z] = [(name, np.dtype('f4').str) for name in _AXES]
    schema = [version, frame.index.name, fields]
    if version == 3:
        schema.append(packed)
    schema = json.dumps(schema)
    filters = (tables.Filters(complevel=level, complib=complib) if level
               else tables.Filters(complevel=0))
    # Bit shuffle groups equivalent bit positions across neighboring
    # trace values. It is lossless and supported by the usual Blosc codec.
    traces = (tables.Filters(complevel=level, complib=complib,
                             shuffle=False, bitshuffle=True)
              if level and complib == 'blosc:lz4' else filters)
    if ROOT in store:
        root = store.get_node(ROOT)
        if root._v_attrs.schema != schema:
            raise ValueError('Compact barcode schema differs from earlier batches')
    else:
        root = h5.create_group('/', ROOT)
        root._v_attrs.schema = schema

    # A failed write may leave an unpublished group. Keep all earlier parts.
    if '_pending' in root:
        h5.remove_node(root, '_pending', recursive=True)
    parts = _parts(root)
    batch = h5.create_group(root, '_pending')
    batch._v_attrs.rows = len(frame)
    if isinstance(frame.index, pandas.RangeIndex) and frame.index.step == 1:
        batch._v_attrs.start = frame.index.start
    else:
        _write_array(batch, 'index', np.ascontiguousarray(frame.index), filters)

    for i, (name, dtype) in enumerate(fields):
        if deferred and name in _AXES:
            batch._v_attrs[name] = transform[[0, 1 if name == 'global_x' else 2]]
            continue
        values = np.ascontiguousarray(frame[name].to_numpy(), dtype=dtype)
        key = 'c%d' % i
        if name in _UNIFORM:
            # Compare stored bits so -0.0, +0.0 and NaN payloads survive.
            bits = values.view('u%d' % values.itemsize)
            if np.all(bits == bits[0]):
                h5.create_array(batch, key, obj=values[:1].reshape(()))
                continue
        if version == 3 and transform is not None and name in _AXES:
            axis = _AXES[name]
            local = frame[axis].to_numpy(dtype=np.float32)
            coeff = transform[[0, 1 if axis == 'x' else 2]]
            if _matches(local, values, coeff):
                batch._v_attrs[name] = coeff
                continue
        if (packed and name.startswith('intensity_')
                and values.dtype == np.float32):
            encoded = tracepack.encode(values)
            if encoded is not None:
                h5.create_array(batch, 'p%d' % i, obj=encoded)
                continue
        _write_array(batch, key, values,
                     traces if name.startswith('intensity_') else filters)
    h5.flush()
    h5.rename_node(batch, 'part_%012d' % len(parts))
    return sum(rows for _, rows in parts) + len(frame)


def _parts(root):
    return [(part, int(part._v_attrs.rows)) for name, part in
            sorted(root._v_groups.items()) if name.startswith('part_')]


class CompactTable:
    """Read the logical rows in append order, irrespective of z values."""

    def __init__(self, store):
        root = store.get_node(ROOT)
        self.version, self.index_name, fields, self.packed = _schema(root)
        self.columns = [name for name, _ in fields]
        self.fields = {name: ('c%d' % i, np.dtype(dtype))
                       for i, (name, dtype) in enumerate(fields)}
        if any(dtype.kind not in 'iuf' for _, dtype in self.fields.values()):
            raise ValueError('Expected numeric compact barcode columns')
        self.fields[None] = ('index', np.dtype(np.int64))
        self.parts = _parts(root)
        self.nrows = sum(rows for _, rows in self.parts)

    def _allocate(self, columns, count):
        return {c: np.empty(count, dtype=self.fields[c][1]) for c in columns}

    def _read(self, batch, start, stop, dest, offset, positions=None, cache=None):
        """Fill a slice of the destination, reading one column at a time."""
        count = stop - start if positions is None else len(positions)
        derived = []
        for name, array in dest.items():
            out = array[offset:offset + count]
            key, _ = self.fields[name]
            if name is None and key not in batch:
                first = int(batch._v_attrs.start) + start
                out[:] = (np.arange(first, first + count, dtype=np.int64)
                          if positions is None else first + positions)
                continue
            if self.version == 3 and name in _AXES and key not in batch:
                derived.append(name)
                continue
            if (self.packed and name and name.startswith('intensity_')
                    and array.dtype == np.float32 and key not in batch):
                node = batch._f_get_child('p' + key[1:])
                values = out if positions is None else np.empty(stop - start, array.dtype)
                tracepack.read(node, int(batch._v_attrs.rows), start, stop, values, cache)
                if positions is not None:
                    out[:] = values[positions]
                continue
            node = batch._f_get_child(key)
            if node.shape == ():
                out.fill(node[()])
            elif positions is None:
                node.read(start, stop, out=out)
            else:
                # A selection need not load an entire table into memory.
                out[:] = node.read(start, stop)[positions]
        # The caller can request global columns alone or before local ones.
        for name in derived:
            axis = _AXES[name]
            if axis in dest:
                local = dest[axis][offset:offset + count]
            else:
                local = batch._f_get_child(self.fields[axis][0]).read(start, stop)
                if positions is not None:
                    local = local[positions]
            dest[name][offset:offset + count] = _project(local, *batch._v_attrs[name])

    def blocks(self, columns, chunk_size, start=0):
        """Read only requested columns, including slices spanning appends."""
        used = 0
        remaining = self.nrows - start
        for batch, rows in self.parts:
            if start >= rows:
                start -= rows
                continue
            cache = {}
            while start < rows:
                if not used:
                    size = min(remaining, chunk_size)
                    block = self._allocate(columns, size)
                end = min(rows, start + size - used)
                self._read(batch, start, end, block, used, cache=cache)
                used += end - start
                start = end
                if used == size:
                    yield block
                    remaining -= size
                    used = 0
            start = 0

    def frame(self, columns=None, mask=None):
        columns = self.columns if columns is None else list(columns)
        count = self.nrows if mask is None else np.count_nonzero(mask)
        data = self._allocate([None] + columns, count)
        source = target = 0
        for batch, rows in self.parts:
            positions = None
            if mask is not None:
                positions = np.flatnonzero(mask[source:source + rows])
            source += rows
            if positions is not None and not len(positions):
                continue
            self._read(batch, 0, rows, data, target, positions)
            target += rows if positions is None else len(positions)
        index = pandas.Index(data.pop(None), name=self.index_name)
        return pandas.DataFrame(data, index=index, columns=columns, copy=False)

    def selected(self, columns, select, chunk_size):
        # Keep one boolean per input row, then allocate exactly the requested
        # output. This avoids retaining wide records for rejected calls.
        mask = np.empty(self.nrows, dtype=bool)
        offset = 0
        for block in self.blocks(columns, chunk_size):
            result = np.asarray(select(*(block[c] for c in columns)))
            n = len(block[columns[0]])
            if result.dtype != np.bool_ or result.shape != (n,):
                raise ValueError('select must return one boolean per row')
            mask[offset:offset + n] = result
            offset += n
        return self.frame(mask=mask)
