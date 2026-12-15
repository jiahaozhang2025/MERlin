"""Lossless encoding of sparse per-bit float32 measurements.

The header has one uint32 bit mask per 32 rows, least significant bit
first. Only a word with all zero bits is omitted. HDF5 handles byte order.
"""
import numpy as np

try:
    from merlin.util._barcode_rows import pack_trace, unpack_trace
except ImportError:
    pack_trace = unpack_trace = None


def encode(values):
    """Return None for dense signals, which use the usual compressed array."""
    words = values.view(np.uint32)
    size = len(words)
    header = (size + 31) // 32
    # The bitmap adds one bit per row. Avoid packing dense traces that
    # generally benefit more from the standard bit shuffle and LZ4.
    if size < 32:
        return None
    if pack_trace is not None and words.flags.aligned:
        data = np.empty(header + size, np.uint32)
        used = pack_trace(words, data)
        return data[:used] if used * 5 <= size * 4 else None

    present = words != 0
    used = header + np.count_nonzero(present)
    if used * 5 > size * 4:
        return None
    data = np.empty(used, np.uint32)
    bits = np.zeros(header * 32, dtype=np.uint8)
    bits[:size] = present
    data[:header] = np.packbits(bits, bitorder='little').view('<u4')
    data[header:] = words[present]
    return data


def _mask(header, size, words):
    raw = header.astype('<u4', copy=False).view(np.uint8)
    bits = np.unpackbits(raw, bitorder='little').view(bool)
    if np.any(bits[size:]) or np.count_nonzero(bits[:size]) != words:
        raise ValueError('Invalid packed trace length or bitmap')
    return bits[:size]


def read(node, size, start, stop, out, cache):
    """Read a full trace or a sequential slice for a projected column."""
    header = (size + 31) // 32
    if not header <= len(node) <= size + header or node.dtype != np.uint32:
        raise ValueError('Invalid packed trace array')
    dest = out.view(np.uint32)
    if start == 0 and stop == size:
        data = node.read()
        if unpack_trace is not None and dest.flags.aligned:
            unpack_trace(data, dest)
            return
        mask = _mask(data[:header], size, len(data) - header)
        values = data[header:]
    else:
        # Keep one bit map and a cursor per requested trace in this plane.
        # The four threshold columns never need these bit maps.
        key = node._v_name
        if key not in cache:
            present = _mask(node.read(0, header), size, len(node) - header)
            cache[key] = (present, header + np.count_nonzero(present[:start]))
        present, pos = cache[key]
        mask = present[start:stop]
        end = pos + np.count_nonzero(mask)
        values = node.read(pos, end)
        cache[key] = present, end
    dest.fill(0)
    dest[mask] = values
