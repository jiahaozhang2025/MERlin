#define PY_SSIZE_T_CLEAN
#include <Python.h>
/* Separable bilinear translation. Retain each horizontally interpolated row
   until both output rows that touch it have consumed it. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Keep the default executable on older nodes. Only enter the specialized
   functions after checking CPU support at module initialization. */
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && \
        __GNUC__ >= 8 && !defined(__clang__)
#define HAVE_WIDE_KERNELS
#define WIDE __attribute__((target("avx512f,avx512bw,avx512vl,fma")))
#define KERNEL static inline __attribute__((always_inline))
#else
#define KERNEL static inline
#endif

KERNEL float finish_pixel(double value, double minimum, double maximum, int integer_camera) {
    if (value < minimum) {
        value = minimum;
    }
    if (value > maximum) {
        value = maximum;
    }
    /* The uint16 camera path truncates before filtering, even when the
       destination is float32. Clamp before casting for all buffer inputs. */
    if (integer_camera) {
        value = value > 0.0 ? value : 0.0;
        value = value < 65535.0 ? value : 65535.0;
        return (float)(int)value;
    }
    return (float)value;
}

#define DEFINE_TRANSLATION(NAME, PIXEL, INTEGER_CAMERA) \
KERNEL void horizontal_##NAME(const PIXEL *row, int width, const int *left, \
                              const int *right, const double *fraction, \
                              int first, int stop, double *out) { \
    if (!row) { \
        memset(out, 0, (size_t)width * sizeof(*out)); \
        return; \
    } \
    if (first < stop) { \
        const PIXEL *start = row + left[first]; \
        const double *weights = fraction + first; \
        double *dest = out + first; \
        for (size_t i = 0; i < (size_t)(stop - first); i++) { \
            dest[i] = (1.0 - weights[i]) * start[i] + weights[i] * start[i + 1]; \
        } \
    } \
    for (int x = 0; x < width; x++) { \
        if (x == first && stop > first) { \
            x = stop - 1; \
            continue; \
        } \
        const double a = left[x] < 0 ? 0.0 : row[left[x]]; \
        const double b = right[x] < 0 ? 0.0 : row[right[x]]; \
        out[x] = (1.0 - fraction[x]) * a + fraction[x] * b; \
    } \
} \
KERNEL void translate_strip_##NAME(const PIXEL *image, int rows, int width, \
                            const int *left, const int *right, const double *fraction_x, \
                            const int *top, const int *bottom, const double *fraction_y, \
                            double *scratch, double minimum, double maximum, float *output) { \
    /* Check once for a contiguous interior shared by all translated rows. */ \
    int first = 0; \
    while (first < width && left[first] < 0) first++; \
    int stop = first; \
    while (stop < width && left[stop] - left[first] == stop - first && \
           right[stop] == left[stop] + 1) stop++; \
    double *upper = scratch; \
    double *lower = scratch + width; \
    int upper_index = -2; \
    int lower_index = -2; \
    for (int y = 0; y < rows; y++) { \
        const int a = top[y]; \
        const int b = bottom[y]; \
        if (a != upper_index) { \
            if (a == lower_index) { \
                double *previous = upper; \
                upper = lower; \
                lower = previous; \
                lower_index = upper_index; \
            } else { \
                horizontal_##NAME(a < 0 ? NULL : image + (size_t)a * width, \
                                  width, left, right, fraction_x, first, stop, upper); \
            } \
            upper_index = a; \
        } \
        float *dst = output + (size_t)y * width; \
        if (fraction_y[y] == 0.0) { \
            for (int x = 0; x < width; x++) { \
                dst[x] = finish_pixel(upper[x], minimum, maximum, INTEGER_CAMERA); \
            } \
            continue; \
        } \
        if (b != lower_index) { \
            horizontal_##NAME(b < 0 ? NULL : image + (size_t)b * width, \
                              width, left, right, fraction_x, first, stop, lower); \
            lower_index = b; \
        } \
        for (int x = 0; x < width; x++) { \
            const double value = (1.0 - fraction_y[y]) * upper[x] + fraction_y[y] * lower[x]; \
            dst[x] = finish_pixel(value, minimum, maximum, INTEGER_CAMERA); \
        } \
    } \
}

DEFINE_TRANSLATION(u16, uint16_t, 1)
DEFINE_TRANSLATION(f64, double, 0)

/* Bilinear affine resampling for finite, 16-bit camera frames.
   Precompute the two column-dependent terms. The common interior
   path can load all four neighbors without edge handling. */

static double sample(const uint16_t *input, int width, int height, int x, int y) {
    if ((unsigned)x >= (unsigned)width || (unsigned)y >= (unsigned)height) {
        return 0.0;
    }
    return input[(size_t)y * width + x];
}

#define BLOCK 32

KERNEL void warp_affine_u16(const uint16_t *input, int height, int width,
                     const double *matrix, const double *column_x,
                     const double *column_y, const int32_t *blocks,
                     double *output, double range[2]) {
    /* Track extrema while each row is still in cache. Bilinear samples of
       uint16 inputs are finite and nonnegative. Parallel accumulators avoid
       a single dependency chain, without changing interpolation arithmetic. */
    double lows[4] = {65536, 65536, 65536, 65536};
    double highs[4] = {0, 0, 0, 0};
    for (int row = 0; row < height; row++) {
        const double offset_x = matrix[1] * row;
        const double offset_y = matrix[4] * row;
        double *result = output + (size_t)row * width;
        for (int col = 0; col < width; ) {
            /* A block has a single pair of input rows and unit column stride.
               Recreate the fractions in double precision, in the same order
               as the scalar path. Avoid an image-sized map of doubles. */
            if (col % BLOCK == 0 && width - col >= BLOCK) {
                const int x0 = blocks[0], y0 = blocks[1];
                blocks += 2;
                if (x0 >= 0 && x0 < width - BLOCK && y0 >= 0 && y0 < height - 1) {
                    const uint16_t *p = input + (size_t)y0 * width + x0;
                    const uint16_t *q = p + width;
                    const double *xs = column_x + col;
                    const double *ys = column_y + col;
                    double *dest = result + col;
                    for (unsigned i = 0; i < BLOCK; i++) {
                        const double dx = xs[i] + offset_x + matrix[2] - (x0 + (int)i);
                        const double dy = ys[i] + offset_y + matrix[5] - y0;
                        const double upper = (1.0 - dx) * p[i] + dx * p[i + 1];
                        const double lower = (1.0 - dx) * q[i] + dx * q[i + 1];
                        dest[i] = (1.0 - dy) * upper + dy * lower;
                    }
                    col += BLOCK;
                    continue;
                }
            }
            const double x = column_x[col] + offset_x + matrix[2];
            const double y = column_y[col] + offset_y + matrix[5];
            const int int_x = (int)x;
            const int int_y = (int)y;
            const int left = int_x - (int_x > x);
            const int top = int_y - (int_y > y);
            const double dx = x - left;
            const double dy = y - top;
            double a, b, c, d;
            if ((unsigned)left < (unsigned)(width - 1) &&
                (unsigned)top < (unsigned)(height - 1)) {
                const uint16_t *pixel = input + (size_t)top * width + left;
                a = pixel[0];
                b = pixel[1];
                c = pixel[width];
                d = pixel[width + 1];
            } else {
                const int right = left + (dx != 0.0);
                const int bottom = top + (dy != 0.0);
                a = sample(input, width, height, left, top);
                b = sample(input, width, height, right, top);
                c = sample(input, width, height, left, bottom);
                d = sample(input, width, height, right, bottom);
            }
            const double upper = (1.0 - dx) * a + dx * b;
            const double lower = (1.0 - dx) * c + dx * d;
            result[col++] = (1.0 - dy) * upper + dy * lower;
        }
        int i = 0;
        for (; i <= width - 4; i += 4) {
            for (int j = 0; j < 4; j++) {
                const double v = result[i + j];
                lows[j] = v < lows[j] ? v : lows[j];
                highs[j] = v > highs[j] ? v : highs[j];
            }
        }
        for (; i < width; i++) {
            lows[0] = result[i] < lows[0] ? result[i] : lows[0];
            highs[0] = result[i] > highs[0] ? result[i] : highs[0];
        }
    }
    for (int j = 1; j < 4; j++) {
        if (lows[j] < lows[0]) lows[0] = lows[j];
        if (highs[j] > highs[0]) highs[0] = highs[j];
    }
    range[0] = lows[0];
    range[1] = highs[0];
}


/* Buffer-only Python interface, so the optional build needs no NumPy headers. */
static int acquire_buffers(PyObject **objects, Py_buffer *views,
                           const Py_ssize_t *lengths, int count, int writable) {
    for (int i = 0; i < count; i++) {
        const int flags = i >= writable ? PyBUF_WRITABLE : PyBUF_SIMPLE;
        if (PyObject_GetBuffer(objects[i], &views[i], flags) < 0) {
            return 0;
        }
        if (views[i].len != lengths[i]) {
            PyErr_SetString(PyExc_ValueError, "Unexpected strip warp buffer size");
            return 0;
        }
    }
    return 1;
}

static void release_buffers(Py_buffer *views, int count) {
    for (int i = 0; i < count; i++) {
        if (views[i].obj != NULL) {
            PyBuffer_Release(&views[i]);
        }
    }
}

static int valid_shape(int height, int width) {
    if (height <= 0 || width <= 0 ||
        (Py_ssize_t)height > PY_SSIZE_T_MAX / (8 * (Py_ssize_t)width)) {
        PyErr_SetString(PyExc_ValueError, "Invalid strip warp shape");
        return 0;
    }
    return 1;
}

static int valid_indices(const int *values, int length, int upper) {
    for (int i = 0; i < length; i++) {
        if (values[i] < -1 || values[i] >= upper) {
            PyErr_SetString(PyExc_ValueError, "Strip warp index is outside the input");
            return 0;
        }
    }
    return 1;
}

KERNEL PyObject *py_affine_u16(PyObject *self, PyObject *args) {
    int height, width;
    PyObject *objects[6];
    Py_buffer views[6] = {0};
    if (!PyArg_ParseTuple(args, "OiiOOOOO", &objects[0], &height, &width,
                         &objects[1], &objects[2], &objects[3], &objects[4], &objects[5])
        || !valid_shape(height, width)) {
        return NULL;
    }
    const Py_ssize_t pixels = (Py_ssize_t)height * width;
    const Py_ssize_t lengths[] = {2 * pixels, 6 * 8, 8 * (Py_ssize_t)width,
                                 8 * (Py_ssize_t)width, 8 * (Py_ssize_t)height * (width / BLOCK),
                                 8 * pixels};
    if (!acquire_buffers(objects, views, lengths, 6, 5)) {
        release_buffers(views, 6);
        return NULL;
    }
    double range[2];
    Py_BEGIN_ALLOW_THREADS
    warp_affine_u16(views[0].buf, height, width, views[1].buf,
                    views[2].buf, views[3].buf, views[4].buf, views[5].buf, range);
    Py_END_ALLOW_THREADS
    release_buffers(views, 6);
    return Py_BuildValue("(dd)", range[0], range[1]);
}

KERNEL PyObject *py_translate_strip(PyObject *self, PyObject *args) {
    int height, width, rows, itemsize;
    double minimum, maximum;
    PyObject *objects[9];
    Py_buffer views[9] = {0};
    if (!PyArg_ParseTuple(args, "OiiiiOOOOOOOddO", &objects[0], &height, &width,
                         &rows, &itemsize, &objects[1], &objects[2], &objects[3],
                         &objects[4], &objects[5], &objects[6], &objects[7],
                         &minimum, &maximum, &objects[8])
        || !valid_shape(height, width) || !valid_shape(rows, width)) {
        return NULL;
    }
    if (itemsize != 2 && itemsize != 8) {
        PyErr_SetString(PyExc_ValueError, "Unsupported strip warp pixel size");
        return NULL;
    }
    const Py_ssize_t columns = width, strip_rows = rows;
    const Py_ssize_t lengths[] = {itemsize * (Py_ssize_t)height * width,
                                 4 * columns, 4 * columns, 8 * columns,
                                 4 * strip_rows, 4 * strip_rows, 8 * strip_rows,
                                 16 * columns, 4 * strip_rows * columns};
    if (!acquire_buffers(objects, views, lengths, 9, 7) ||
        !valid_indices(views[1].buf, width, width) ||
        !valid_indices(views[2].buf, width, width) ||
        !valid_indices(views[4].buf, rows, height) ||
        !valid_indices(views[5].buf, rows, height)) {
        release_buffers(views, 9);
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    if (itemsize == 2) {
        translate_strip_u16(views[0].buf, rows, width, views[1].buf, views[2].buf,
                            views[3].buf, views[4].buf, views[5].buf, views[6].buf,
                            views[7].buf, minimum, maximum, views[8].buf);
    } else {
        translate_strip_f64(views[0].buf, rows, width, views[1].buf, views[2].buf,
                            views[3].buf, views[4].buf, views[5].buf, views[6].buf,
                            views[7].buf, minimum, maximum, views[8].buf);
    }
    Py_END_ALLOW_THREADS
    release_buffers(views, 9);
    Py_RETURN_NONE;
}

#ifdef HAVE_WIDE_KERNELS
/* The 13-tap Gaussian used for sigma=3. Keep the last 13 horizontally
   filtered rows, then subtract the vertical result from the original row.
   OpenCV on supported builds accumulates the row from left to right and
   the symmetric column from the center out. The Python caller checks this
   rounding convention before using the specialization. */
#include <immintrin.h>

static WIDE void highpass13(float *image, int height, int width,
                            const float *weights, float *scratch) {
    float *padded = scratch + (size_t)13 * width + 16;
    for (int y = -6; y < height; y++) {
        int next = y + 6;
        if (next < height) {
            const float *source = image + (size_t)next * width;
            float *row = scratch + (size_t)(next % 13) * width;
            for (int j = 1; j <= 6; j++) {
                padded[-j] = source[0];
                padded[width - 1 + j] = source[width - 1];
            }
            memcpy(padded, source, width * sizeof(float));
            for (int x = 0; x < width; x += 16) {
                __m512 sum = _mm512_setzero_ps();
                for (int j = 0; j < 13; j++) {
                    sum = _mm512_fmadd_ps(_mm512_loadu_ps(padded + x + j - 6),
                                          _mm512_set1_ps(weights[j]), sum);
                }
                _mm512_storeu_ps(row + x, sum);
            }
        }
        if (y < 0) continue;
        const float *rows[13];
        for (int j = 0; j < 13; j++) {
            int r = y + j - 6;
            if (r < 0) r = 0;
            if (r >= height) r = height - 1;
            rows[j] = scratch + (size_t)(r % 13) * width;
        }
        float *dst = image + (size_t)y * width;
        for (int x = 0; x < width; x += 16) {
            __m512 sum = _mm512_mul_ps(_mm512_loadu_ps(rows[6] + x),
                                        _mm512_set1_ps(weights[6]));
            for (int j = 1; j <= 6; j++) {
                __m512 pair = _mm512_add_ps(_mm512_loadu_ps(rows[6 - j] + x),
                                            _mm512_loadu_ps(rows[6 + j] + x));
                sum = _mm512_fmadd_ps(pair, _mm512_set1_ps(weights[6 + j]), sum);
            }
            _mm512_storeu_ps(dst + x, _mm512_sub_ps(_mm512_loadu_ps(dst + x), sum));
        }
    }
}

static PyObject *py_highpass13(PyObject *self, PyObject *args) {
    int height, width;
    PyObject *objects[2];
    Py_buffer views[2] = {0};
    if (!PyArg_ParseTuple(args, "OOii", &objects[0], &objects[1], &height, &width)
        || !valid_shape(height, width)) return NULL;
    if (width % 16 || width > INT_MAX - 16 || height > INT_MAX - 6) {
        PyErr_SetString(PyExc_ValueError, "Unsupported highpass dimensions");
        return NULL;
    }
    const Py_ssize_t lengths[] = {13 * 4, 4 * (Py_ssize_t)height * width};
    if (!acquire_buffers(objects, views, lengths, 2, 1)) {
        release_buffers(views, 2);
        return NULL;
    }
    float *scratch = PyMem_Malloc(((size_t)14 * width + 32) * sizeof(float));
    if (!scratch) {
        release_buffers(views, 2);
        return PyErr_NoMemory();
    }
    Py_BEGIN_ALLOW_THREADS
    highpass13(views[1].buf, height, width, views[0].buf, scratch);
    Py_END_ALLOW_THREADS
    PyMem_Free(scratch);
    release_buffers(views, 2);
    Py_RETURN_NONE;
}

static WIDE PyObject *wide_affine(PyObject *self, PyObject *args) {
    return py_affine_u16(self, args);
}

static WIDE PyObject *wide_translate(PyObject *self, PyObject *args) {
    return py_translate_strip(self, args);
}
#endif

static PyMethodDef methods[] = {
    {"affine_u16", py_affine_u16, METH_VARARGS, "Resample a uint16 image."},
    {"translate_strip", py_translate_strip, METH_VARARGS, "Translate a strip using full-image coordinates."},
    {NULL, NULL, 0, NULL}
};

#ifdef HAVE_WIDE_KERNELS
static PyMethodDef wide_methods[] = {
    {"affine_u16", wide_affine, METH_VARARGS, "Resample a uint16 image."},
    {"translate_strip", wide_translate, METH_VARARGS, "Translate a strip."},
    {"highpass13", py_highpass13, METH_VARARGS, "Subtract a separable 13-tap blur in place."},
    {NULL, NULL, 0, NULL}
};
#endif

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_strip_warp", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__strip_warp(void) {
#ifdef HAVE_WIDE_KERNELS
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma")) {
        module.m_methods = wide_methods;
    }
#endif
    return PyModule_Create(&module);
}
