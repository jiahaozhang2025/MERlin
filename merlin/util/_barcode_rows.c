#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

/* Interleave columns after NumPy has done the dtype conversions. A row
   ends in three uint16s, so even the int64 index can be unaligned. */
static void pack(unsigned char *out, const unsigned char *index,
                 const float *values, const unsigned char *ids,
                 const unsigned char *small, size_t rows, size_t pitch,
                 size_t columns) {
    const size_t stride = 22 + 4 * columns;
    for (size_t i = 0; i < rows;) {
        unsigned char *dst = out + stride * i;
        size_t j = 0, count = 1;
#if defined(__SSE2__) || defined(_M_X64)
        /* Finish four adjacent records while their cache lines are hot. */
        if (i + 4 <= rows) {
            count = 4;
            for (; j + 4 <= columns; j += 4) {
                const float *src = values + pitch * j + i;
                __m128 a = _mm_loadu_ps(src);
                __m128 b = _mm_loadu_ps(src + pitch);
                __m128 c = _mm_loadu_ps(src + 2 * pitch);
                __m128 d = _mm_loadu_ps(src + 3 * pitch);
                _MM_TRANSPOSE4_PS(a, b, c, d);
                unsigned char *p = dst + 8 + 4 * j;
                _mm_storeu_ps((float *)p, a);
                _mm_storeu_ps((float *)(p + stride), b);
                _mm_storeu_ps((float *)(p + 2 * stride), c);
                _mm_storeu_ps((float *)(p + 3 * stride), d);
            }
        }
#endif
        for (size_t r = 0; r < count; r++, dst += stride) {
            memcpy(dst, index + (i + r) * 8, 8);
            for (size_t k = j; k < columns; k++)
                memcpy(dst + 8 + 4 * k, values + k * pitch + i + r, 4);
            for (size_t k = 0; k < 2; k++)
                memcpy(dst + stride - 14 + 4 * k, ids + 4 * (k * pitch + i + r), 4);
            for (size_t k = 0; k < 3; k++)
                memcpy(dst + stride - 6 + 2 * k, small + 2 * (k * pitch + i + r), 2);
        }
        i += count;
    }
}

static PyObject *pack_rows(PyObject *self, PyObject *args) {
    PyObject *objects[5], *result = NULL;
    Py_buffer b[5] = {{0}};
    const int sizes[] = {1, 8, 4, 4, 2};
    if (!PyArg_ParseTuple(args, "OOOOO", &objects[0], &objects[1], &objects[2],
                          &objects[3], &objects[4])) return NULL;
    for (int k = 0; k < 5; k++) {
        int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
        if (k == 0) flags |= PyBUF_WRITABLE;
        if (PyObject_GetBuffer(objects[k], &b[k], flags) < 0) goto done;
        if (b[k].ndim != (k == 1 ? 1 : 2) || b[k].itemsize != sizes[k] ||
            (k == 0 && strcmp(b[k].format, "B")) ||
            (k == 1 && strcmp(b[k].format, "q") && strcmp(b[k].format, "l")) ||
            (k == 2 && (strcmp(b[k].format, "f") || (uintptr_t)b[k].buf % 4)) ||
            (k == 3 && strcmp(b[k].format, "i") && strcmp(b[k].format, "l")) ||
            (k == 4 && strcmp(b[k].format, "H"))) {
            PyErr_SetString(PyExc_ValueError, "Invalid barcode packing buffer");
            goto done;
        }
    }
    Py_ssize_t n = b[1].shape[0], pitch = b[2].shape[1], cols = b[2].shape[0];
    if (n < 1 || n > pitch || cols < 1 || cols > (PY_SSIZE_T_MAX - 22) / 4 ||
        b[0].shape[0] != n || b[0].shape[1] != 22 + 4 * cols ||
        b[3].shape[0] != 2 || b[4].shape[0] != 3 ||
        b[3].shape[1] != pitch || b[4].shape[1] != pitch) {
        PyErr_SetString(PyExc_ValueError, "Incompatible barcode packing dimensions");
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    pack(b[0].buf, b[1].buf, b[2].buf, b[3].buf, b[4].buf, n, pitch, cols);
    Py_END_ALLOW_THREADS
    Py_INCREF(Py_None);
    result = Py_None;
done:
    for (int k = 0; k < 5; k++) PyBuffer_Release(&b[k]);
    return result;
}

/* A trace contains ceil(n/32) bitmap words, then the nonzero uint32
   words in row order. Integer tests preserve -0.0 and NaN payloads.
   Validate lengths before each expansion, even for a damaged file. */
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && \
        __GNUC__ >= 8 && !defined(__clang__)
#include <immintrin.h>
#define TRACE_SIMD __attribute__((target("avx512f,popcnt")))

static TRACE_SIMD size_t compress32(const uint32_t *src, uint32_t *dst,
                                    uint32_t *mask) {
    __m512i a = _mm512_loadu_si512(src);
    __m512i b = _mm512_loadu_si512(src + 16);
    unsigned low = _mm512_test_epi32_mask(a, a);
    unsigned high = _mm512_test_epi32_mask(b, b);
    *mask = low | (high << 16);
    _mm512_mask_compressstoreu_epi32(dst, low, a);
    _mm512_mask_compressstoreu_epi32(dst + __builtin_popcount(low), high, b);
    return __builtin_popcount(*mask);
}

static TRACE_SIMD size_t expand32(const uint32_t *src, uint32_t *dst,
                                  uint32_t mask, size_t available) {
    size_t count = __builtin_popcount(mask);
    if (count <= available) {
        _mm512_storeu_si512(dst, _mm512_maskz_expandloadu_epi32(mask, src));
        src += __builtin_popcount(mask & 65535);
        _mm512_storeu_si512(dst + 16, _mm512_maskz_expandloadu_epi32(mask >> 16, src));
    }
    return count;
}
#endif

static PyObject *trace_words(PyObject *args, int encode) {
    Py_buffer src = {0}, dst = {0};
    PyObject *a, *b, *result = NULL;
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT;
    if (!PyArg_ParseTuple(args, "OO", &a, &b)) return NULL;
    if (PyObject_GetBuffer(a, &src, flags) < 0) return NULL;
    if (PyObject_GetBuffer(b, &dst, flags | PyBUF_WRITABLE) < 0) goto done;
    if (src.ndim != 1 || dst.ndim != 1 || src.itemsize != 4 || dst.itemsize != 4 ||
        strcmp(src.format, "I") || strcmp(dst.format, "I") ||
        (uintptr_t)src.buf % 4 || (uintptr_t)dst.buf % 4 ||
        src.len <= 0 || dst.len <= 0 ||
        ((uintptr_t)dst.buf < (uintptr_t)src.buf + src.len &&
         (uintptr_t)src.buf < (uintptr_t)dst.buf + dst.len)) {
        PyErr_SetString(PyExc_ValueError, "Expected separate uint32 trace buffers");
        goto done;
    }
    size_t n = (encode ? src.len : dst.len) / 4;
    size_t words = (encode ? dst.len : src.len) / 4;
    size_t header = (n + 31) / 32;
    if (words < header || (encode && words - header < n)) goto invalid;
    uint32_t *dense = encode ? src.buf : dst.buf;
    uint32_t *packed = encode ? dst.buf : src.buf;
    size_t pos = header, i = 0;
#ifdef TRACE_SIMD
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("popcnt")) {
        for (; i + 32 <= n; i += 32) {
            if (encode) {
                pos += compress32(dense + i, packed + pos, packed + i / 32);
            } else {
                pos += expand32(packed + pos, dense + i, packed[i / 32], words - pos);
                if (pos > words) goto invalid;
            }
        }
    }
#endif
    for (; i < n; i += 32) {
        size_t count = n - i < 32 ? n - i : 32;
        if (encode) {
            uint32_t mask = 0;
            for (size_t j = 0; j < count; j++) {
                uint32_t value = dense[i + j];
                packed[pos] = value;
                pos += value != 0;
                mask |= (uint32_t)(value != 0) << j;
            }
            packed[i / 32] = mask;
        } else {
            uint32_t mask = packed[i / 32];
            for (size_t j = 0; j < count; j++, mask >>= 1) {
                if ((mask & 1) && pos == words) goto invalid;
                dense[i + j] = (mask & 1) ? packed[pos++] : 0;
            }
            if (mask) goto invalid;
        }
    }
    if (!encode && pos != words) goto invalid;
    result = PyLong_FromSize_t(pos);
    goto done;
invalid:
    PyErr_SetString(PyExc_ValueError, "Invalid packed trace length or bitmap");
done:
    PyBuffer_Release(&dst);
    PyBuffer_Release(&src);
    return result;
}

static PyObject *pack_trace(PyObject *self, PyObject *args) {
    return trace_words(args, 1);
}

static PyObject *unpack_trace(PyObject *self, PyObject *args) {
    return trace_words(args, 0);
}

static PyMethodDef methods[] = {
    {"pack", pack_rows, METH_VARARGS, "Interleave numeric barcode columns."},
    {"pack_trace", pack_trace, METH_VARARGS, "Encode a trace into uint32 words."},
    {"unpack_trace", unpack_trace, METH_VARARGS, "Expand a trace into uint32 words."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_barcode_rows", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__barcode_rows(void) {
    return PyModule_Create(&module);
}
