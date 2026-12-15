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

#ifdef HAVE_WIDE_KERNELS
#include <immintrin.h>

/* GCC can leave the uint16 truncation loop scalar even when the same
   interpolation for a floating image is vectorized. Clip in double,
   truncate as for the camera, and only then convert to float. */
static WIDE int vertical_camera(const double *upper, const double *lower,
                                double dy, double minimum, double maximum,
                                float *dst, int width) {
    const __m512d top = _mm512_set1_pd(1.0 - dy);
    const __m512d bottom = _mm512_set1_pd(dy);
    const __m512d lo = _mm512_set1_pd(minimum);
    const __m512d hi = _mm512_set1_pd(maximum);
    int i = 0;
    for (; i <= width - 8; i += 8) {
        __m512d v = _mm512_loadu_pd(upper + i);
        if (dy != 0.0) {
            v = _mm512_add_pd(_mm512_mul_pd(top, v),
                              _mm512_mul_pd(bottom, _mm512_loadu_pd(lower + i)));
        }
        v = _mm512_min_pd(hi, _mm512_max_pd(lo, v));
        v = _mm512_min_pd(_mm512_max_pd(v, _mm512_setzero_pd()), _mm512_set1_pd(65535.0));
        _mm256_storeu_ps(dst + i, _mm256_cvtepi32_ps(_mm512_cvttpd_epi32(v)));
    }
    return i;
}
#endif

KERNEL void vertical(const double *upper, const double *lower, int width,
                     double dy, double minimum, double maximum,
                     int camera, int wide, int clip, float *dst) {
    int x = 0;
#ifdef HAVE_WIDE_KERNELS
    if (wide && camera) {
        x = vertical_camera(upper, lower, dy, minimum, maximum, dst, width);
    }
#endif
    if (dy == 0.0) {
        for (; x < width; x++) {
            dst[x] = clip ? finish_pixel(upper[x], minimum, maximum, camera) : (float)upper[x];
        }
    } else {
        for (; x < width; x++) {
            const double value = (1.0 - dy) * upper[x] + dy * lower[x];
            dst[x] = clip ? finish_pixel(value, minimum, maximum, camera) : (float)value;
        }
    }
}

/* A row provider can supply a temporary double row instead of reading a
   materialized frame. The direct camera and float paths pass NULL. */
typedef const void *(*RowReader)(void *context, int row);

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
                            double *scratch, double minimum, double maximum, float *output, int wide, \
                            RowReader reader, void *context) { \
    /* Check once for a contiguous interior shared by all translated rows. */ \
    int first = 0; \
    while (first < width && left[first] < 0) first++; \
    int stop = first; \
    /* For integral shifts an affine row's finite neighbor has zero \
       weight. Include it in the vector loop when it is safe to load. */ \
    while (stop < width && left[stop] - left[first] == stop - first && \
           (right[stop] == left[stop] + 1 || \
            (reader && fraction_x[stop] == 0.0 && left[stop] < width - 1))) stop++; \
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
                horizontal_##NAME(a < 0 ? NULL : reader ? reader(context, a) : \
                                  image + (size_t)a * width, \
                                  width, left, right, fraction_x, first, stop, upper); \
            } \
            upper_index = a; \
        } \
        float *dst = output + (size_t)y * width; \
        if (fraction_y[y] != 0.0 && b != lower_index) { \
            horizontal_##NAME(b < 0 ? NULL : reader ? reader(context, b) : \
                              image + (size_t)b * width, \
                              width, left, right, fraction_x, first, stop, lower); \
            lower_index = b; \
        } \
        vertical(upper, lower, width, fraction_y[y], minimum, maximum, \
                 INTEGER_CAMERA, wide, reader == NULL, dst); \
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

#ifdef HAVE_WIDE_KERNELS
/* Reduce while the interpolated row is still in cache. Every sample is a
   finite, nonnegative combination of uint16 values or zero padding. */
static WIDE void row_range(const double *row, int width, double *low, double *high) {
    __m512d lo = _mm512_set1_pd(*low);
    __m512d hi = _mm512_set1_pd(*high);
    /* Four independent extrema let the next vectors start without
       waiting for the previous min/max pair to finish. */
    __m512d lows[4] = {lo, lo, lo, lo}, highs[4] = {hi, hi, hi, hi};
    int x = 0;
    for (; x <= width - 32; x += 32) {
        #pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
            __m512d values = _mm512_loadu_pd(row + x + 8 * k);
            lows[k] = _mm512_min_pd(lows[k], values);
            highs[k] = _mm512_max_pd(highs[k], values);
        }
    }
    lo = _mm512_min_pd(_mm512_min_pd(lows[0], lows[1]), _mm512_min_pd(lows[2], lows[3]));
    hi = _mm512_max_pd(_mm512_max_pd(highs[0], highs[1]), _mm512_max_pd(highs[2], highs[3]));
    for (; x <= width - 8; x += 8) {
        __m512d values = _mm512_loadu_pd(row + x);
        lo = _mm512_min_pd(lo, values);
        hi = _mm512_max_pd(hi, values);
    }
    *low = _mm512_reduce_min_pd(lo);
    *high = _mm512_reduce_max_pd(hi);
    for (; x < width; x++) {
        if (row[x] < *low) *low = row[x];
        if (row[x] > *high) *high = row[x];
    }
}
#endif

#define BLOCK 32

/* Composing the two maps gives each round a different source origin.
   Avoid a full block map per round. Both x-i and y are affine in i, so
   their endpoints bound the whole block. Use the scalar sampler near
   integer boundaries to allow for rounding of the coordinate arithmetic. */
KERNEL void direct_origin(const double *xs, const double *ys, const double *m,
                          double ox, double oy, int width, int height, int *x0, int *y0) {
    const int end = BLOCK - 1;
    const double x = xs[0] + ox + m[2], y = ys[0] + oy + m[5];
    *x0 = *y0 = -1;
    if (!(x >= 0 && x < width - BLOCK && y >= 0 && y < height - 1)) return;
    const int left = (int)x, top = (int)y;
    const double a = x - left, b = xs[end] + ox + m[2] - (left + end);
    const double c = y - top, d = ys[end] + oy + m[5] - top;
    const double eps = 1e-6;  /* coordinates bounded to 1e8 by the caller */
    if (a > eps && a < 1 - eps && b > eps && b < 1 - eps &&
        c > eps && c < 1 - eps && d > eps && d < 1 - eps) {
        *x0 = left;
        *y0 = top;
    }
}

KERNEL void warp_affine_u16(const uint16_t *input, int height, int width,
                     const double *matrix, const double *column_x,
                     const double *column_y, const int32_t *blocks,
                     double *output, float *direct, double range[2], int wide, int first, int stop) {
    /* Track extrema while each row is still in cache. Bilinear samples of
       uint16 inputs are finite and nonnegative. Parallel accumulators avoid
       a single dependency chain, without changing interpolation arithmetic. */
    double lows[4] = {65536, 65536, 65536, 65536};
    double highs[4] = {0, 0, 0, 0};
    if (!direct) blocks += (size_t)first * (width / BLOCK) * 2;
    for (int row = first; row < stop; row++) {
        const double offset_x = matrix[1] * row;
        const double offset_y = matrix[4] * row;
        const size_t offset = (size_t)(row - first) * width;
        double *result = direct ? NULL : output + offset;
        for (int col = 0; col < width; ) {
            /* A block has a single pair of input rows and unit column stride.
               Recreate the fractions in double precision, in the same order
               as the scalar path. Avoid an image-sized map of doubles. */
            if (col % BLOCK == 0 && width - col >= BLOCK) {
                int x0, y0;
                if (direct) {
                    direct_origin(column_x + col, column_y + col, matrix,
                                  offset_x, offset_y, width, height, &x0, &y0);
                } else {
                    x0 = blocks[0];
                    y0 = blocks[1];
                    blocks += 2;
                }
                if (x0 >= 0 && x0 < width - BLOCK && y0 >= 0 && y0 < height - 1) {
                    const uint16_t *p = input + (size_t)y0 * width + x0;
                    const uint16_t *q = p + width;
                    const double *xs = column_x + col;
                    const double *ys = column_y + col;
                    /* Widen col + i before addition. A potentially wrapping
                       32-bit index prevents GCC from vectorizing the stores
                       on the default two-pass path. */
                    for (size_t i = 0; i < BLOCK; i++) {
                        const double dx = xs[i] + offset_x + matrix[2] - (x0 + (int)i);
                        const double dy = ys[i] + offset_y + matrix[5] - y0;
                        const double upper = (1.0 - dx) * p[i] + dx * p[i + 1];
                        const double lower = (1.0 - dx) * q[i] + dx * q[i + 1];
                        const double value = (1.0 - dy) * upper + dy * lower;
                        if (direct) direct[offset + col + i] = (float)value;
                        else result[col + i] = value;
                    }
                    col += BLOCK;
                    continue;
                }
            }
            const double x = column_x[col] + offset_x + matrix[2];
            const double y = column_y[col] + offset_y + matrix[5];
            if (direct && !(x > -1 && x < width && y > -1 && y < height)) {
                direct[offset + col++] = 0.0f;
                continue;
            }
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
            const double value = (1.0 - dy) * upper + dy * lower;
            if (direct) direct[offset + col] = (float)value;
            else result[col] = value;
            col++;
        }
        if (direct) continue;
#ifdef HAVE_WIDE_KERNELS
        if (wide) {
            row_range(result, width, lows, highs);
            continue;
        }
#endif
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
    if (direct) return;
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

KERNEL PyObject *affine(PyObject *args, int wide) {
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
                    views[2].buf, views[3].buf, views[4].buf, views[5].buf,
                    NULL, range, wide, 0, height);
    Py_END_ALLOW_THREADS
    release_buffers(views, 6);
    return Py_BuildValue("(dd)", range[0], range[1]);
}

static PyObject *py_affine_u16(PyObject *self, PyObject *args) {
    return affine(args, 0);
}

KERNEL PyObject *affine_strip(PyObject *args) {
    int height, width, first, stop;
    PyObject *objects[5];
    Py_buffer views[5] = {0};
    if (!PyArg_ParseTuple(args, "OiiOOOiiO", &objects[0], &height, &width,
                          &objects[1], &objects[2], &objects[3], &first, &stop, &objects[4])
            || !valid_shape(height, width)) return NULL;
    if (first < 0 || stop <= first || stop > height) {
        PyErr_SetString(PyExc_ValueError, "Invalid affine strip bounds");
        return NULL;
    }
    const Py_ssize_t cols = width;
    const Py_ssize_t lengths[] = {2 * cols * height, 6 * 8, 8 * cols, 8 * cols,
                                  4 * cols * (stop - first)};
    if (!acquire_buffers(objects, views, lengths, 5, 4)) {
        release_buffers(views, 5);
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    warp_affine_u16(views[0].buf, height, width, views[1].buf, views[2].buf, views[3].buf,
                    NULL, NULL, views[4].buf, NULL, 0, first, stop);
    Py_END_ALLOW_THREADS
    release_buffers(views, 5);
    Py_RETURN_NONE;
}

static PyObject *py_affine_strip(PyObject *self, PyObject *args) {
    return affine_strip(args);
}

typedef struct {
    const uint16_t *image;
    int height, width;
    const double *matrix, *column_x, *column_y;
    const int32_t *blocks;
    double *row;
    double low, high;
} AffineRows;

KERNEL const void *read_affine_row(AffineRows *src, int row, int wide) {
    double range[2];
    warp_affine_u16(src->image, src->height, src->width, src->matrix,
                    src->column_x, src->column_y, src->blocks,
                    src->row, NULL, range, wide, row, row + 1);
    if (range[0] < src->low) src->low = range[0];
    if (range[1] > src->high) src->high = range[1];
    return src->row;
}

static const void *affine_row(void *context, int row) {
    return read_affine_row(context, row, 0);
}

KERNEL PyObject *affine_translate(PyObject *args, int wide, RowReader reader) {
    int height, width, rows;
    PyObject *objects[13];
    Py_buffer views[13] = {0};
    if (!PyArg_ParseTuple(args, "OiiiOOOOOOOOOOOO", &objects[0], &height, &width, &rows,
                         &objects[1], &objects[2], &objects[3], &objects[4],
                         &objects[5], &objects[6], &objects[7], &objects[8],
                         &objects[9], &objects[10], &objects[11], &objects[12])
        || !valid_shape(height, width) || !valid_shape(rows, width)) {
        return NULL;
    }
    const Py_ssize_t columns = width, strip_rows = rows;
    const Py_ssize_t lengths[] = {2 * (Py_ssize_t)height * width, 6 * 8,
                                 8 * columns, 8 * columns, 8 * (Py_ssize_t)height * (width / BLOCK),
                                 4 * columns, 4 * columns, 8 * columns,
                                 4 * strip_rows, 4 * strip_rows, 8 * strip_rows,
                                 24 * columns, 4 * strip_rows * columns};
    if (!acquire_buffers(objects, views, lengths, 13, 11) ||
        !valid_indices(views[5].buf, width, width) ||
        !valid_indices(views[6].buf, width, width) ||
        !valid_indices(views[8].buf, rows, height) ||
        !valid_indices(views[9].buf, rows, height)) {
        release_buffers(views, 13);
        return NULL;
    }
    /* One affine row feeds the translation's two horizontal rows. Report
       the local range so the caller can check the global clipping rules. */
    double *scratch = views[11].buf;
    AffineRows src = {views[0].buf, height, width, views[1].buf, views[2].buf,
                      views[3].buf, views[4].buf, scratch + 2 * columns, 65536., 0.};
    Py_BEGIN_ALLOW_THREADS
    translate_strip_f64(NULL, rows, width, views[5].buf, views[6].buf,
                        views[7].buf, views[8].buf, views[9].buf, views[10].buf,
                        scratch, 0., 65536., views[12].buf, wide, reader, &src);
    Py_END_ALLOW_THREADS
    release_buffers(views, 13);
    if (src.low > src.high) src.low = 0.;  /* Entirely outside the image. */
    return Py_BuildValue("(dd)", src.low, src.high);
}

static PyObject *py_affine_translate(PyObject *self, PyObject *args) {
    return affine_translate(args, 0, affine_row);
}

KERNEL PyObject *translate(PyObject *args, int wide) {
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
                            views[7].buf, minimum, maximum, views[8].buf, wide, NULL, NULL);
    } else {
        translate_strip_f64(views[0].buf, rows, width, views[1].buf, views[2].buf,
                            views[3].buf, views[4].buf, views[5].buf, views[6].buf,
                            views[7].buf, minimum, maximum, views[8].buf, wide, NULL, NULL);
    }
    Py_END_ALLOW_THREADS
    release_buffers(views, 9);
    Py_RETURN_NONE;
}

static PyObject *py_translate_strip(PyObject *self, PyObject *args) {
    return translate(args, 0);
}

#ifdef HAVE_WIDE_KERNELS
/* The 13-tap Gaussian used for sigma=3. Store 13 horizontal rows and,
   for a final sigma=1 low-pass, five horizontal residual rows. Match
   the installed OpenCV accumulation order (checked by the caller). */
typedef struct {
    float *data;
    int start, column, rows, cols, stride;
    const float *low;
} BandOutput;

static WIDE inline __m512 rectify(__m512 value) {
    /* As in numpy.maximum(value, 0), keep NaNs and replace -0 with +0. */
    const __m512 zero = _mm512_setzero_ps();
    return _mm512_mask_mov_ps(value, _mm512_cmp_ps_mask(value, zero, _CMP_LE_OQ), zero);
}

static WIDE void horizontal5(const float *src, float *row, int width, const float *k) {
    for (int x = 0; x < width; x += 16) {
        __m512 near_pair = _mm512_add_ps(_mm512_loadu_ps(src + x - 1),
                                         _mm512_loadu_ps(src + x + 1));
        __m512 far_pair = _mm512_add_ps(_mm512_loadu_ps(src + x - 2),
                                        _mm512_loadu_ps(src + x + 2));
        __m512 sum = _mm512_mul_ps(near_pair, _mm512_set1_ps(k[1]));
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(src + x), _mm512_set1_ps(k[2]), sum);
        _mm512_storeu_ps(row + x, _mm512_fmadd_ps(far_pair, _mm512_set1_ps(k[0]), sum));
    }
}

static WIDE void vertical5(const float *ring, int y, int height, int width,
                           const BandOutput *out) {
    const float *rows[5];
    const float *k = out->low;
    for (int j = 0; j < 5; j++) {
        int r = y + j - 2;
        if (r < 0) r = 0;
        if (r >= height) r = height - 1;
        rows[j] = ring + (size_t)(r % 5) * width + out->column;
    }
    float *dst = out->data + (size_t)(y - out->start) * out->stride;
    for (int x = 0; x < out->cols; x += 16) {
        int left = out->cols - x;
        __mmask16 active = left >= 16 ? 0xffff : (1u << left) - 1;
        __m512 sum = _mm512_mul_ps(_mm512_maskz_loadu_ps(active, rows[2] + x),
                                    _mm512_set1_ps(k[2]));
        for (int j = 1; j <= 2; j++) {
            __m512 pair = _mm512_add_ps(_mm512_maskz_loadu_ps(active, rows[2 - j] + x),
                                        _mm512_maskz_loadu_ps(active, rows[2 + j] + x));
            sum = _mm512_fmadd_ps(pair, _mm512_set1_ps(k[2 + j]), sum);
        }
        _mm512_mask_storeu_ps(dst + x, active, rectify(sum));
    }
}

/* The 13 high-pass rows, one padded row and five low-pass rows occupy
   28.6 KiB at this width. Keep the source and the rings close in cache. */
#define FILTER_COLS 384

static WIDE void horizontal13(const float *src, float *row, int width, const float *k) {
    int x = 0;
    for (; x <= width - 128; x += 128) {
        /* Eight independent vectors preserve OpenCV's left-to-right
           accumulation. Alternate direct loads and shifts of neighboring
           vectors to reduce loads that cross cache lines. Each side of
           src has at least one readable vector, including at the edges. */
        __m512 sum[8] = {0};
        __m512i pixels[10];
        for (int i = 0; i < 10; i++)
            pixels[i] = _mm512_loadu_si512(src + x + (i - 1) * 16);
        /* The shift count must be an immediate. */
#define LOAD_TAP(j) do { \
    for (int i = 0; i < 8; i++) { \
        __m512 v = _mm512_loadu_ps(src + x + i * 16 + (j) - 6); \
        sum[i] = _mm512_fmadd_ps(v, _mm512_set1_ps(k[j]), sum[i]); \
    } \
} while (0)
#define SHIFT_TAP(j) do { \
    for (int i = 0; i < 8; i++) { \
        int a = i + ((j) > 6); \
        __m512i v = _mm512_alignr_epi32(pixels[a + 1], pixels[a], ((j) + 10) % 16); \
        sum[i] = _mm512_fmadd_ps(_mm512_castsi512_ps(v), _mm512_set1_ps(k[j]), sum[i]); \
    } \
} while (0)
        LOAD_TAP(0);  SHIFT_TAP(1);
        LOAD_TAP(2);  SHIFT_TAP(3);
        LOAD_TAP(4);  SHIFT_TAP(5);
        LOAD_TAP(6);  SHIFT_TAP(7);
        LOAD_TAP(8);  SHIFT_TAP(9);
        LOAD_TAP(10); SHIFT_TAP(11);
        LOAD_TAP(12);
#undef SHIFT_TAP
#undef LOAD_TAP
        for (int i = 0; i < 8; i++) _mm512_storeu_ps(row + x + i * 16, sum[i]);
    }
    for (; x < width; x += 16) {
        __m512 sum = _mm512_setzero_ps();
        for (int j = 0; j < 13; j++) {
            sum = _mm512_fmadd_ps(_mm512_loadu_ps(src + x + j - 6),
                                  _mm512_set1_ps(k[j]), sum);
        }
        _mm512_storeu_ps(row + x, sum);
    }
}

KERNEL WIDE void residual13(const float **rows, const float *source, float *dst,
                            int x, int vectors, const float *k, int clip) {
    __m512 sum[4];
    for (int i = 0; i < vectors; i++) {
        sum[i] = _mm512_mul_ps(_mm512_loadu_ps(rows[6] + x + 16 * i), _mm512_set1_ps(k[6]));
    }
    for (int j = 1; j <= 6; j++) {
        for (int i = 0; i < vectors; i++) {
            int col = x + 16 * i;
            __m512 pair = _mm512_add_ps(_mm512_loadu_ps(rows[6 - j] + col),
                                        _mm512_loadu_ps(rows[6 + j] + col));
            sum[i] = _mm512_fmadd_ps(pair, _mm512_set1_ps(k[6 + j]), sum[i]);
        }
    }
    for (int i = 0; i < vectors; i++) {
        int col = x + 16 * i;
        __m512 v = _mm512_sub_ps(_mm512_loadu_ps(source + col), sum[i]);
        _mm512_storeu_ps(dst + col, clip ? rectify(v) : v);
    }
}

static WIDE void filter_tile(float *image, int height, int pitch, int left, int width,
                             const float *weights, float *scratch, const BandOutput *out) {
    float *padded = scratch + (size_t)13 * width + 16;
    float *ring = padded + width + 16;
    const int blur = out->low != NULL;
    for (int y = -6; y < height; y++) {
        int next = y + 6;
        if (next < height) {
            const float *source = image + (size_t)next * pitch;
            float *row = scratch + (size_t)(next % 13) * width;
            /* Interior tiles read the halo straight from the original row.
               Only true image boundaries use replicated pixels. */
            if (left == 0 || left + width == pitch) {
                __m512 before = left ? _mm512_loadu_ps(source - 16) : _mm512_set1_ps(source[0]);
                __m512 after = left + width < pitch ? _mm512_loadu_ps(source + width) :
                                                     _mm512_set1_ps(source[width - 1]);
                _mm512_storeu_ps(padded - 16, before);
                memcpy(padded, source, width * sizeof(float));
                _mm512_storeu_ps(padded + width, after);
                source = padded;
            }
            horizontal13(source, row, width, weights);
        }
        if (y < 0) continue;
        const int emit = y >= out->start && y < out->start + out->rows;
        if (out->data && !blur && !emit) continue;
        const float *rows[13];
        for (int j = 0; j < 13; j++) {
            int r = y + j - 6;
            if (r < 0) r = 0;
            if (r >= height) r = height - 1;
            rows[j] = scratch + (size_t)(r % 13) * width;
        }
        float *source = image + (size_t)y * pitch;
        float *dst = source;
        if (out->data) {
            dst = blur || out->cols != width ? padded :
                  out->data + (size_t)(y - out->start) * out->stride;
        }
        int x = 0;
        const int clip = out->data && !blur;
        for (; x <= width - 64; x += 64)
            residual13(rows, source, dst, x, 4, weights, clip);
        for (; x < width; x += 16)
            residual13(rows, source, dst, x, 1, weights, clip);
        if (blur) {
            padded[-2] = padded[-1] = padded[0];
            padded[width + 1] = padded[width] = padded[width - 1];
            horizontal5(padded, ring + (size_t)(y % 5) * width, width, out->low);
            if (y - 2 >= out->start && y - 2 < out->start + out->rows)
                vertical5(ring, y - 2, height, width, out);
        } else if (out->data && out->cols != width) {
            memcpy(out->data + (size_t)(y - out->start) * out->stride,
                   padded + out->column, out->cols * sizeof(float));
        }
    }
    if (blur) {
        for (int y = height - 2; y < height; y++) {
            if (y >= out->start && y < out->start + out->rows)
                vertical5(ring, y, height, width, out);
        }
    }
}

static WIDE void highpass13(float *image, int height, int width, int tile_width,
                            const float *weights, float *scratch, const BandOutput *out) {
    if (tile_width == width) {
        /* In-place filtering needs the original neighbors across the row. */
        filter_tile(image, height, width, 0, width, weights, scratch, out);
        return;
    }
    /* Only the 5-tap blur needs residuals beyond an output tile. Overlap
       the input tiles by whole vectors and write each output exactly once. */
    const int radius = out->low ? 2 : 0;
    const int end = out->column + out->cols;
    for (int x = out->column; x < end; ) {
        int left = x < radius ? 0 : (x - radius) & ~15;
        int cols = width - left < tile_width ? width - left : tile_width;
        int stop = left + cols == width ? width : left + cols - radius;
        if (stop > end) stop = end;
        BandOutput tile = *out;
        tile.data += x - out->column;
        tile.column = x - left;
        tile.cols = stop - x;
        filter_tile(image + left, height, width, left, cols, weights, scratch, &tile);
        x = stop;
    }
}

static PyObject *filter_rows(PyObject *args, int band) {
    int height, width;
    PyObject *objects[4] = {NULL};
    Py_buffer views[4] = {0};
    BandOutput out = {0};
    if (band) {
        if (!PyArg_ParseTuple(args, "OOiiOOiiii", &objects[0], &objects[1], &height, &width,
                              &objects[2], &objects[3], &out.start, &out.column,
                              &out.rows, &out.cols)) return NULL;
    } else if (!PyArg_ParseTuple(args, "OOii", &objects[0], &objects[1], &height, &width)) {
        return NULL;
    }
    if (!valid_shape(height, width)) return NULL;
    if (width % 16 || width > INT_MAX - 16 || height > INT_MAX - 6 ||
        (band && (height < 13 || out.start < 0 || out.column < 0 ||
                  out.rows <= 0 || out.cols <= 0 || out.start > height - out.rows ||
                  out.column > width - out.cols))) {
        PyErr_SetString(PyExc_ValueError, "Unsupported highpass dimensions");
        return NULL;
    }
    const int blur = band && objects[2] != Py_None;
    /* Only the last buffer is writable. Omit the optional 5-tap
       kernel when emitting a band without a low-pass filter. */
    const int dest = band ? (blur ? 3 : 2) : 1;
    const Py_ssize_t bytes = 4 * (Py_ssize_t)out.rows * out.cols;
    if (band && !blur) objects[2] = objects[3];
    const Py_ssize_t lengths[] = {13 * 4, 4 * (Py_ssize_t)height * width,
                                  blur ? 5 * 4 : bytes, bytes};
    if (!acquire_buffers(objects, views, lengths, dest + 1, dest)) {
        release_buffers(views, 4);
        return NULL;
    }
    out.low = blur ? views[2].buf : NULL;
    out.data = band ? views[dest].buf : NULL;
    out.stride = out.cols;
    /* Tiling re-reads neighboring columns after writing each tile.
       Preserve full-row processing for in-place and overlapping buffers. */
    const uintptr_t src = (uintptr_t)views[1].buf, dst = (uintptr_t)out.data;
    const int separate = band && (dst >= src + views[1].len || src >= dst + bytes);
    const int cols = separate && width > FILTER_COLS ? FILTER_COLS : width;
    /* Align the row rings to a cache line. Each row is a multiple of 16 floats. */
    size_t bytes_needed = ((size_t)(blur ? 19 : 14) * cols + 32) * sizeof(float);
    void *allocation = PyMem_Malloc(bytes_needed + 63);
    if (!allocation) {
        release_buffers(views, 4);
        return PyErr_NoMemory();
    }
    float *scratch = (float *)(((uintptr_t)allocation + 63) & ~(uintptr_t)63);
    Py_BEGIN_ALLOW_THREADS
    highpass13(views[1].buf, height, width, cols, views[0].buf, scratch, &out);
    Py_END_ALLOW_THREADS
    PyMem_Free(allocation);
    release_buffers(views, 4);
    Py_RETURN_NONE;
}

static PyObject *py_highpass13(PyObject *self, PyObject *args) {
    return filter_rows(args, 0);
}

static PyObject *py_filter_band(PyObject *self, PyObject *args) {
    return filter_rows(args, 1);
}

static WIDE PyObject *wide_affine(PyObject *self, PyObject *args) {
    return affine(args, 1);
}

static WIDE PyObject *wide_affine_strip(PyObject *self, PyObject *args) {
    return affine_strip(args);
}

static WIDE const void *wide_affine_row(void *context, int row) {
    return read_affine_row(context, row, 1);
}

static WIDE PyObject *wide_affine_translate(PyObject *self, PyObject *args) {
    return affine_translate(args, 1, wide_affine_row);
}

static WIDE PyObject *wide_translate(PyObject *self, PyObject *args) {
    return translate(args, 1);
}
#endif

static PyMethodDef methods[] = {
    {"affine_strip", py_affine_strip, METH_VARARGS, "Sample a composed transform into a float32 strip."},
    {"affine_u16", py_affine_u16, METH_VARARGS, "Resample a uint16 image."},
    {"affine_translate", py_affine_translate, METH_VARARGS, "Correct and translate rows."},
    {"translate_strip", py_translate_strip, METH_VARARGS, "Translate a strip using full-image coordinates."},
    {NULL, NULL, 0, NULL}
};

#ifdef HAVE_WIDE_KERNELS
static PyMethodDef wide_methods[] = {
    {"affine_strip", wide_affine_strip, METH_VARARGS, "Sample a composed transform into a float32 strip."},
    {"affine_u16", wide_affine, METH_VARARGS, "Resample a uint16 image."},
    {"affine_translate", wide_affine_translate, METH_VARARGS, "Correct and translate rows."},
    {"translate_strip", wide_translate, METH_VARARGS, "Translate a strip."},
    {"filter_band", py_filter_band, METH_VARARGS, "Filter into the cropped decoder band."},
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
