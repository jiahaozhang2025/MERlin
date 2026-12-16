#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* This optional module never enables AVX-512 for the Python entry points.
   Other builds and older CPUs use the existing blocked PyTorch decoder. */
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && \
        __GNUC__ >= 8 && !defined(__clang__)
#include <immintrin.h>
#define WIDE __attribute__((target("avx512f")))
#define MAX_BITS 64
#define LANES 64

/* For ordinary calibration values, bracket the exact division with two
   products. If both round to the same float32 value, the quotient must
   round there too. Otherwise divide this group exactly as before. */
static WIDE inline __m256 calibrate8(const float *src, __m512d offset,
                                     __m512d reciprocal, __m512d scale) {
    __m512d a = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(src)), offset);
    __m512d q = _mm512_mul_pd(a, reciprocal);
    /* 2^-49 is 16 times the unit roundoff in double precision. This
       covers the reciprocal, product, endpoint and division roundings.
       The bounds below keep nonzero finite intermediates normal. */
    __m256 lower = _mm512_cvtpd_ps(_mm512_mul_pd(q, _mm512_set1_pd(1.0 - 0x1p-49)));
    __m256 upper = _mm512_cvtpd_ps(_mm512_mul_pd(q, _mm512_set1_pd(1.0 + 0x1p-49)));
    if (_mm256_movemask_ps(_mm256_cmp_ps(lower, upper, _CMP_NEQ_UQ)))
        return _mm512_cvtpd_ps(_mm512_div_pd(a, scale));
    return lower;
}

/* Keep NumPy's float64 calibration, then round to float32 before squaring.
   Accumulate along the slow (bit) axis in order, without FMA contraction. */
static WIDE void normalize(const float *image, size_t stride,
                           const double *scale, const double *bg,
                           float *traces, float *norms, size_t bits, size_t n) {
    double reciprocals[MAX_BITS];
    for (size_t b = 0; b < bits; b++) {
        /* A float32 input minus a background in this range is zero or
           has ample exponent headroom even after scaling. */
        double offset = fabs(bg[b]);
        int ordinary = scale[b] >= 0x1p-64 && scale[b] <= 0x1p64 &&
                       (offset == 0.0 || (offset >= 0x1p-256 && offset <= 0x1p256));
        reciprocals[b] = ordinary ? 1.0 / scale[b] : 0.0;
    }
    for (size_t pos = 0; pos < n; pos += 256) {
        size_t count = n - pos < 256 ? n - pos : 256;
        float *mag = norms + pos;
        memset(mag, 0, count * sizeof(float));
        for (size_t b = 0; b < bits; b++) {
            const float *src = image + b * stride + pos;
            float *dst = traces + b * n + pos;
            const double s = scale[b], offset = bg[b];
            size_t i = 0;
            if (reciprocals[b] != 0.0) {
                __m512d off = _mm512_set1_pd(offset), divisor = _mm512_set1_pd(s);
                __m512d inv = _mm512_set1_pd(reciprocals[b]);
                for (; i + 8 <= count; i += 8) {
                    __m256 x = calibrate8(src + i, off, inv, divisor);
                    _mm256_storeu_ps(dst + i, x);
                    __m256 sum = _mm256_add_ps(_mm256_loadu_ps(mag + i), _mm256_mul_ps(x, x));
                    _mm256_storeu_ps(mag + i, sum);
                }
            }
            for (; i < count; i++) {
                float x = (float)(((double)src[i] - offset) / s);
                dst[i] = x;
                mag[i] += x * x;
            }
        }
        size_t i = 0;
        for (; i + 16 <= count; i += 16) {
            __m512 sum = _mm512_loadu_ps(mag + i);
            __mmask16 zero = _mm512_cmp_ps_mask(sum, _mm512_setzero_ps(), _CMP_EQ_OQ);
            _mm512_storeu_ps(mag + i, _mm512_mask_mov_ps(
                _mm512_sqrt_ps(sum), zero, _mm512_set1_ps(1.0f)));
        }
        for (; i < count; i++)
            mag[i] = mag[i] == 0.0f ? 1.0f : sqrtf(mag[i]);
        for (size_t b = 0; b < bits; b++) {
            float *dst = traces + b * n + pos;
            for (size_t i = 0; i < count; i++)
                dst[i] /= mag[i];
        }
    }
}

/* Cache the four-bit codebook's common coefficient once per input value.
   Iterate over codewords with the top score and index in registers. Strict
   comparison gives the first codeword on ties, including identical rows. */
static WIDE void match(const float *traces, const int32_t *plan, int codes,
                       size_t bits, size_t n, int32_t *ids, float *scores) {
    __m512 values[MAX_BITS][LANES / 16];
    for (size_t pos = 0; pos < n; pos += LANES) {
        __mmask16 valid[LANES / 16];
        __m512 best[LANES / 16];
        __m512i winner[LANES / 16];
        for (int k = 0; k < LANES / 16; k++) {
            size_t start = pos + 16 * k;
            valid[k] = start >= n ? 0 : n - start >= 16 ? 0xffff : (1u << (n - start)) - 1;
            best[k] = _mm512_set1_ps(-INFINITY);
            winner[k] = _mm512_setzero_si512();
        }
        for (size_t b = 0; b < bits; b++) {
            const float *p = traces + b * n + pos;
            for (int k = 0; k < LANES / 16; k++) {
                __m512 x = valid[k] ? _mm512_maskz_loadu_ps(valid[k], p + 16 * k)
                                    : _mm512_setzero_ps();
                values[b][k] = _mm512_mul_ps(_mm512_set1_ps(0.5f), x);
            }
        }
        for (int c = 0; c < codes; c++) {
            const int32_t *row = plan + 4 * (size_t)c;
            __m512i index = _mm512_set1_epi32(c);
            #pragma GCC unroll 4
            for (int k = 0; k < LANES / 16; k++) {
                __m512 s = _mm512_add_ps(values[row[0]][k], values[row[1]][k]);
                s = _mm512_add_ps(s, values[row[2]][k]);
                s = _mm512_add_ps(s, values[row[3]][k]);
                __mmask16 better = _mm512_cmp_ps_mask(s, best[k], _CMP_GT_OQ);
                winner[k] = _mm512_mask_mov_epi32(winner[k], better, index);
                best[k] = _mm512_max_ps(best[k], s);
            }
        }
        for (int k = 0; k < LANES / 16 && valid[k]; k++) {
            _mm512_mask_storeu_epi32(ids + pos + 16 * k, valid[k], winner[k]);
            _mm512_mask_storeu_ps(scores + pos + 16 * k, valid[k], best[k]);
        }
    }
}

/* Experimental float32 path. Reuse the calibrated signals for both the
   squared norm and exhaustive scoring. Each vector tracks its first winner
   in codebook order. The common denominator is applied only to that winner.
   Optional per-bit output is normalized directly into the final plane. */
static WIDE void fused(const float *image, const float *inverse, const float *bg,
                       const int32_t *plan, int codes, size_t bits, size_t n,
                       int32_t *ids, float *norms, float *distances,
                       float *traces, size_t stride) {
    __m512 values[MAX_BITS][LANES / 16];
    const __m512 zero = _mm512_setzero_ps();
    for (size_t pos = 0; pos < n; pos += LANES) {
        __mmask16 valid[LANES / 16];
        __m512 sum[LANES / 16], best[LANES / 16];
        __m512i winner[LANES / 16];
        for (int k = 0; k < LANES / 16; k++) {
            size_t start = pos + 16 * k;
            valid[k] = start >= n ? 0 : n - start >= 16 ? 0xffff : (1u << (n - start)) - 1;
            sum[k] = zero;
            best[k] = _mm512_set1_ps(-INFINITY);
            winner[k] = _mm512_setzero_si512();
        }
        for (size_t b = 0; b < bits; b++) {
            const float *src = image + b * n + pos;
            __m512 offset = _mm512_set1_ps(bg[b]), scale = _mm512_set1_ps(inverse[b]);
            #pragma GCC unroll 4
            for (int k = 0; k < LANES / 16; k++) {
                __m512 x = valid[k] ? _mm512_maskz_loadu_ps(valid[k], src + 16 * k) : zero;
                x = _mm512_mul_ps(_mm512_sub_ps(x, offset), scale);
                sum[k] = _mm512_fmadd_ps(x, x, sum[k]);
                values[b][k] = x;
            }
        }
        for (int c = 0; c < codes; c++) {
            const int32_t *p = plan + (size_t)4 * c;
            __m512i index = _mm512_set1_epi32(c);
            #pragma GCC unroll 4
            for (int k = 0; k < LANES / 16; k++) {
                __m512 a = _mm512_add_ps(values[p[0]][k], values[p[1]][k]);
                __m512 b = _mm512_add_ps(values[p[2]][k], values[p[3]][k]);
                __m512 score = _mm512_add_ps(a, b);
                __mmask16 better = _mm512_cmp_ps_mask(score, best[k], _CMP_GT_OQ);
                winner[k] = _mm512_mask_mov_epi32(winner[k], better, index);
                best[k] = _mm512_max_ps(best[k], score);
            }
        }
        for (int k = 0; k < LANES / 16 && valid[k]; k++) {
            size_t start = pos + 16 * k;
            __m512 mag = _mm512_sqrt_ps(sum[k]);
            mag = _mm512_mask_mov_ps(mag, _mm512_cmp_ps_mask(mag, zero, _CMP_EQ_OQ),
                                     _mm512_set1_ps(1.0f));
            __m512 d2 = _mm512_sub_ps(_mm512_set1_ps(2.0f), _mm512_div_ps(best[k], mag));
            _mm512_mask_storeu_epi32(ids + start, valid[k], winner[k]);
            _mm512_mask_storeu_ps(norms + start, valid[k], mag);
            _mm512_mask_storeu_ps(distances + start, valid[k], _mm512_sqrt_ps(_mm512_max_ps(zero, d2)));
            if (traces) {
                for (size_t b = 0; b < bits; b++)
                    _mm512_mask_storeu_ps(traces + b * stride + start, valid[k],
                                          _mm512_div_ps(values[b][k], mag));
            }
        }
    }
}

static int buffer(PyObject *obj, Py_buffer *v, const char *format, int ndim, int write) {
    int flags = PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (write ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, v, flags) < 0)
        return 0;
    if (v->ndim != ndim || strcmp(v->format, format) ||
            v->itemsize != (format[0] == 'd' ? 8 : 4) ||
            (uintptr_t)v->buf % v->itemsize) {
        PyErr_SetString(PyExc_ValueError, "Unexpected sparse decoder buffer layout");
        return 0;
    }
    return 1;
}

static PyObject *py_normalize(PyObject *self, PyObject *args) {
    PyObject *image, *scale, *bg, *traces, *mag, *result = NULL;
    Py_ssize_t offset;
    Py_buffer v[5] = {{0}};
    if (!PyArg_ParseTuple(args, "OnOOOO", &image, &offset, &scale, &bg, &traces, &mag))
        return NULL;
    if (!buffer(image, &v[0], "f", 2, 0) || !buffer(scale, &v[1], "d", 1, 0) ||
        !buffer(bg, &v[2], "d", 1, 0) || !buffer(traces, &v[3], "f", 2, 1) ||
        !buffer(mag, &v[4], "f", 1, 1))
        goto done;
    Py_ssize_t bits = v[0].shape[0], stride = v[0].shape[1], n = v[4].shape[0];
    if (bits < 1 || bits > MAX_BITS || n < 1 || offset < 0 || offset > stride - n ||
        v[1].shape[0] != bits || v[2].shape[0] != bits ||
        v[3].shape[0] != bits || v[3].shape[1] != n) {
        PyErr_SetString(PyExc_ValueError, "Incompatible calibration or image dimensions");
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    normalize((const float *)v[0].buf + offset, stride, v[1].buf, v[2].buf,
              v[3].buf, v[4].buf, bits, n);
    Py_END_ALLOW_THREADS
    Py_INCREF(Py_None);
    result = Py_None;
done:
    for (int i = 0; i < 5; i++)
        PyBuffer_Release(&v[i]);
    return result;
}

static int32_t *copy_plan(const Py_buffer *plan, Py_ssize_t bits) {
    /* Own the validated indices while the GIL is released. */
    int32_t *copy = PyMem_Malloc(plan->len);
    if (!copy) {
        PyErr_NoMemory();
        return NULL;
    }
    memcpy(copy, plan->buf, plan->len);
    for (Py_ssize_t i = 0; i < plan->len / 4; i++) {
        if (copy[i] < 0 || copy[i] >= bits) {
            PyMem_Free(copy);
            PyErr_SetString(PyExc_ValueError, "Codeword bit outside trace");
            return NULL;
        }
    }
    return copy;
}

static PyObject *py_fused(PyObject *self, PyObject *args) {
    PyObject *image, *inv, *bg, *plan, *ids, *mag, *dist, *traces, *result = NULL;
    Py_buffer v[8] = {{0}};
    if (!PyArg_ParseTuple(args, "OOOOOOOO", &image, &inv, &bg, &plan,
                           &ids, &mag, &dist, &traces))
        return NULL;
    if (!buffer(image, &v[0], "f", 2, 0) || !buffer(inv, &v[1], "f", 1, 0) ||
        !buffer(bg, &v[2], "f", 1, 0) || !buffer(plan, &v[3], "i", 2, 0) ||
        !buffer(ids, &v[4], "i", 1, 1) || !buffer(mag, &v[5], "f", 1, 1) ||
        !buffer(dist, &v[6], "f", 1, 1))
        goto done;
    Py_ssize_t bits = v[0].shape[0], n = v[0].shape[1], codes = v[3].shape[0];
    if (bits < 4 || bits > MAX_BITS || n < 1 || codes < 1 || codes > INT32_MAX ||
        v[1].shape[0] != bits || v[2].shape[0] != bits || v[3].shape[1] != 4 ||
        v[4].shape[0] != n || v[5].shape[0] != n || v[6].shape[0] != n) {
        PyErr_SetString(PyExc_ValueError, "Incompatible fused decoder dimensions");
        goto done;
    }
    size_t stride = 0;
    if (traces != Py_None) {
        Py_buffer *t = &v[7];
        if (PyObject_GetBuffer(traces, t, PyBUF_STRIDES | PyBUF_FORMAT | PyBUF_WRITABLE) < 0)
            goto done;
        if (t->ndim != 2 || strcmp(t->format, "f") || t->itemsize != 4 ||
            t->shape[0] != bits || t->shape[1] != n || t->strides[1] != 4 ||
            t->strides[0] < 4 * n || t->strides[0] % 4 || (uintptr_t)t->buf % 4) {
            PyErr_SetString(PyExc_ValueError, "Invalid fused trace destination");
            goto done;
        }
        stride = t->strides[0] / 4;
    }
    int32_t *copy = copy_plan(&v[3], bits);
    if (!copy)
        goto done;
    Py_BEGIN_ALLOW_THREADS
    fused(v[0].buf, v[1].buf, v[2].buf, copy, (int)codes, bits, n,
          v[4].buf, v[5].buf, v[6].buf, v[7].buf, stride);
    Py_END_ALLOW_THREADS
    PyMem_Free(copy);
    Py_INCREF(Py_None);
    result = Py_None;
done:
    for (int i = 0; i < 8; i++)
        PyBuffer_Release(&v[i]);
    return result;
}

static PyObject *py_match(PyObject *self, PyObject *args) {
    PyObject *traces, *plan, *ids, *scores, *result = NULL;
    Py_buffer v[4] = {{0}};
    if (!PyArg_ParseTuple(args, "OOOO", &traces, &plan, &ids, &scores))
        return NULL;
    if (!buffer(traces, &v[0], "f", 2, 0) || !buffer(plan, &v[1], "i", 2, 0) ||
        !buffer(ids, &v[2], "i", 1, 1) || !buffer(scores, &v[3], "f", 1, 1))
        goto done;
    Py_ssize_t bits = v[0].shape[0], n = v[0].shape[1], codes = v[1].shape[0];
    if (bits < 4 || bits > MAX_BITS || n < 1 || codes < 1 || codes > INT32_MAX ||
        v[1].shape[1] != 4 || v[2].shape[0] != n || v[3].shape[0] != n) {
        PyErr_SetString(PyExc_ValueError, "Incompatible sparse decoder dimensions");
        goto done;
    }
    int32_t *copy = copy_plan(&v[1], bits);
    if (!copy)
        goto done;
    Py_BEGIN_ALLOW_THREADS
    match(v[0].buf, copy, (int)codes, bits, n, v[2].buf, v[3].buf);
    Py_END_ALLOW_THREADS
    PyMem_Free(copy);
    Py_INCREF(Py_None);
    result = Py_None;
done:
    for (int i = 0; i < 4; i++)
        PyBuffer_Release(&v[i]);
    return result;
}

static PyMethodDef methods[] = {
    {"fused", py_fused, METH_VARARGS, "Experimental float32 weight-four pixel scoring."},
    {"normalize", py_normalize, METH_VARARGS, "Calibrate and normalize a contiguous pixel range."},
    {"match", py_match, METH_VARARGS, "Return the best weight-four dot product and index."},
    {NULL, NULL, 0, NULL}
};
#endif

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_sparse_decode", NULL, -1, NULL
};

PyMODINIT_FUNC PyInit__sparse_decode(void) {
#if defined(WIDE)
    if (__builtin_cpu_supports("avx512f"))
        module.m_methods = methods;
#endif
    return PyModule_Create(&module);
}
