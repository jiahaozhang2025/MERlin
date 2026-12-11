#define PY_SSIZE_T_CLEAN
#include <Python.h>
/* Separable bilinear translation. Retain each horizontally interpolated row
   until both output rows that touch it have consumed it. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define DEFINE_TRANSLATION(NAME, PIXEL) \
static void horizontal_##NAME(const PIXEL *row, int width, const int *left, \
                              const int *right, const double *fraction, double *out) { \
    if (!row) { \
        memset(out, 0, (size_t)width * sizeof(*out)); \
        return; \
    } \
    for (int x = 0; x < width; x++) { \
        const double a = left[x] < 0 ? 0.0 : row[left[x]]; \
        const double b = right[x] < 0 ? 0.0 : row[right[x]]; \
        out[x] = (1.0 - fraction[x]) * a + fraction[x] * b; \
    } \
} \
void translate_strip_##NAME(const PIXEL *image, int height, int width, \
                     const int *left, const int *right, const double *fraction_x, \
                     const int *top, const int *bottom, const double *fraction_y, \
                     double *scratch, double *output) { \
    double *upper = scratch; \
    double *lower = scratch + width; \
    int upper_index = -2; \
    int lower_index = -2; \
    for (int y = 0; y < height; y++) { \
        int a = top[y]; \
        int b = bottom[y]; \
        if (a != upper_index) { \
            if (a == lower_index) { \
                double *previous = upper; \
                upper = lower; \
                lower = previous; \
                lower_index = upper_index; \
            } else { \
                horizontal_##NAME(a < 0 ? NULL : image + (size_t)a * width, \
                                  width, left, right, fraction_x, upper); \
            } \
            upper_index = a; \
        } \
        double *dst = output + (size_t)y * width; \
        if (fraction_y[y] == 0.0) { \
            memcpy(dst, upper, (size_t)width * sizeof(*dst)); \
            continue; \
        } \
        if (b != lower_index) { \
            horizontal_##NAME(b < 0 ? NULL : image + (size_t)b * width, \
                              width, left, right, fraction_x, lower); \
            lower_index = b; \
        } \
        for (int x = 0; x < width; x++) { \
            dst[x] = (1.0 - fraction_y[y]) * upper[x] + fraction_y[y] * lower[x]; \
        } \
    } \
} \
void translate_##NAME(const PIXEL *image, int height, int width, \
                     const int *left, const int *right, const double *fraction_x, \
                     const int *top, const int *bottom, const double *fraction_y, \
                     double *scratch, double *output) { \
    translate_strip_##NAME(image, height, width, left, right, fraction_x, \
                           top, bottom, fraction_y, scratch, output); \
}

DEFINE_TRANSLATION(u16, uint16_t)
DEFINE_TRANSLATION(f64, double)

/* Bilinear affine resampling for finite, 16-bit camera frames.
   Precompute the two column-dependent terms. The common interior
   path can load all four neighbors without edge handling. */
#include <stddef.h>
#include <stdint.h>

static double sample(const uint16_t *input, int width, int height, int x, int y) {
    if ((unsigned)x >= (unsigned)width || (unsigned)y >= (unsigned)height) {
        return 0.0;
    }
    return input[(size_t)y * width + x];
}

void warp_affine_u16(const uint16_t *input, int height, int width,
                     const double *matrix, const double *column_x,
                     const double *column_y, double *output) {
    for (int row = 0; row < height; row++) {
        const double offset_x = matrix[1] * row;
        const double offset_y = matrix[4] * row;
        double *result = output + (size_t)row * width;
        for (int col = 0; col < width; col++) {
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
            result[col] = (1.0 - dy) * upper + dy * lower;
        }
    }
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

static PyObject *py_affine_u16(PyObject *self, PyObject *args) {
    int height, width;
    PyObject *objects[5];
    Py_buffer views[5] = {0};
    if (!PyArg_ParseTuple(args, "OiiOOOO", &objects[0], &height, &width,
                         &objects[1], &objects[2], &objects[3], &objects[4])
        || !valid_shape(height, width)) {
        return NULL;
    }
    const Py_ssize_t pixels = (Py_ssize_t)height * width;
    const Py_ssize_t lengths[] = {2 * pixels, 6 * 8, 8 * (Py_ssize_t)width,
                                 8 * (Py_ssize_t)width, 8 * pixels};
    if (!acquire_buffers(objects, views, lengths, 5, 4)) {
        release_buffers(views, 5);
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    warp_affine_u16(views[0].buf, height, width, views[1].buf,
                    views[2].buf, views[3].buf, views[4].buf);
    Py_END_ALLOW_THREADS
    release_buffers(views, 5);
    Py_RETURN_NONE;
}

static PyObject *py_translate_strip(PyObject *self, PyObject *args) {
    int height, width, rows, itemsize;
    PyObject *objects[9];
    Py_buffer views[9] = {0};
    if (!PyArg_ParseTuple(args, "OiiiiOOOOOOOO", &objects[0], &height, &width,
                         &rows, &itemsize, &objects[1], &objects[2], &objects[3],
                         &objects[4], &objects[5], &objects[6], &objects[7], &objects[8])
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
                                 16 * columns, 8 * strip_rows * columns};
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
                            views[7].buf, views[8].buf);
    } else {
        translate_strip_f64(views[0].buf, rows, width, views[1].buf, views[2].buf,
                            views[3].buf, views[4].buf, views[5].buf, views[6].buf,
                            views[7].buf, views[8].buf);
    }
    Py_END_ALLOW_THREADS
    release_buffers(views, 9);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"affine_u16", py_affine_u16, METH_VARARGS, "Resample a uint16 image."},
    {"translate_strip", py_translate_strip, METH_VARARGS, "Translate a strip using full-image coordinates."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_strip_warp", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__strip_warp(void) {
    return PyModule_Create(&module);
}
