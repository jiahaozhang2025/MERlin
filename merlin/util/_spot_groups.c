#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Reduce connected components in label order. Each group's
   indices stay in raster order, so even cancellation in float64 sums is
   handled in the same order as np.bincount on a masked plane. */
static void summarize(const int32_t *pixels, const int32_t *decoded,
                      const float *magnitude, const float *distance,
                      const float *traces, int width, size_t plane, size_t bits,
                      size_t groups, int32_t *ids, double *xy, float *values,
                      int filter_only) {
    const int32_t *areas = ids + groups;
    const int32_t *p = pixels;
    const size_t fields = filter_only ? 2 : 4;
    for (size_t g = 0; g < groups; g++) {
        double sx = 0, sy = 0, sm = 0, sd = 0;
        float high = -INFINITY, low = INFINITY;
        int count = areas[g];
        ids[2 * groups + g] = decoded[*p];
        for (int j = 0; j < count; j++) {
            int i = *p++;
            sx += i % width;
            sy += i / width;
            float m = magnitude[i], d = distance[i];
            sm += m;
            if (!filter_only) {
                sd += d;
                if (m >= high || isnan(m)) high = m;
            }
            if (d <= low || isnan(d)) low = d;
        }
        xy[g] = sx / count;
        xy[groups + g] = sy / count;
        values[g] = (float)(sm / count);
        if (!filter_only) {
            values[groups + g] = high;
            values[2 * groups + g] = (float)(sd / count);
        }
        values[(fields - 1) * groups + g] = low;
    }

    /* Amortize the indirect reads and short-loop overhead over four bits.
       Retain division in double precision, including for small areas. */
    size_t b = 0;
    for (; b + 4 <= bits; b += 4) {
        const float *src = traces + b * plane;
        float *out = values + (fields + b) * groups;
        p = pixels;
        for (size_t g = 0; g < groups; g++) {
            double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int count = areas[g];
            for (int j = 0; j < count; j++) {
                int i = *p++;
                s0 += src[i];
                s1 += src[plane + i];
                s2 += src[2 * plane + i];
                s3 += src[3 * plane + i];
            }
            out[g] = (float)(s0 / count);
            out[groups + g] = (float)(s1 / count);
            out[2 * groups + g] = (float)(s2 / count);
            out[3 * groups + g] = (float)(s3 / count);
        }
    }
    for (; b < bits; b++) {
        p = pixels;
        for (size_t g = 0; g < groups; g++) {
            double sum = 0;
            for (int j = 0; j < areas[g]; j++)
                sum += traces[plane * b + *p++];
            values[(fields + b) * groups + g] = (float)(sum / areas[g]);
        }
    }
}

/* Each provisional component stores its size or a negative link to an
   earlier component. The earliest pixel must win every merge so final
   labels follow the same raster order as measure.label(decoded + 1). */
static inline int root_label(int32_t *table, int label) {
    int root = label;
    while (table[root] < 0) root = -table[root];
    while (label != root) {
        int parent = -table[label];
        table[label] = -root;
        label = parent;
    }
    return root;
}

static int label_and_count(const int32_t *decoded, int n, int width,
                           int32_t *labels, int32_t *table) {
    int largest = 0;
    for (int row = 0; row < n; row += width) {
        for (int i = row; i < row + width; i++) {
            int32_t code = decoded[i];
            if (code == -1) {
                labels[i] = 0;
                continue;
            }
            int up = i - width, label = 0;
            if (row && decoded[up] == code) {
                /* All other matching predecessors touch the north pixel. */
                label = root_label(table, labels[up]);
            } else {
                /* West and northwest already touch each other. Only the
                   northeast neighbour can bridge two distinct roots. */
                if (i > row) {
                    if (decoded[i - 1] == code)
                        label = root_label(table, labels[i - 1]);
                    else if (row && decoded[up - 1] == code)
                        label = root_label(table, labels[up - 1]);
                }
                if (row && i + 1 < row + width && decoded[up + 1] == code) {
                    int other = root_label(table, labels[up + 1]);
                    if (!label) label = other;
                    else if (other && other != label) {
                        int first = label < other ? label : other;
                        int last = label < other ? other : label;
                        table[first] += table[last];
                        table[last] = -first;
                        label = first;
                    }
                }
            }
            if (!label) label = ++largest;
            labels[i] = label;
            table[label]++;
        }
    }
    return largest;
}

/* The ordinary path labels and counts in one pass. When a label image
   was requested, reuse the explicit scikit-image labels instead. */
static int group_pixels(const int64_t *labels, const int32_t *decoded,
                        int n, int width, int minimum, int32_t *cursor,
                        int32_t *pixels, int32_t **pairs, int32_t *provisional) {
    int largest = 0, groups = 0;
    if (provisional) {
        largest = label_and_count(decoded, n, width, provisional, cursor);
    } else {
        for (int i = 0; i < n; i++) {
            int64_t label = labels[i];
            if (label < 0 || label > n) return -1;
            if (label > largest) largest = (int)label;
            cursor[label]++;
        }
    }
    for (int i = 1; i <= largest; i++) {
        /* Parents have smaller indices and are already flattened. */
        if (cursor[i] < 0) {
            int parent = -cursor[i];
            if (cursor[parent] < 0) cursor[i] = cursor[parent];
        } else {
            groups += cursor[i] >= minimum;
        }
    }
    if (!groups) return 0;
    *pairs = malloc(2 * (size_t)groups * sizeof(int32_t));
    if (!*pairs) return -2;
    /* Negative entries remain links. n is outside the pixel index range
       and marks background and rejected roots. Count every root for the
       public ID, including spots below the area threshold. */
    int pos = 0, g = 0, id = 0;
    cursor[0] = n;
    for (int i = 1; i <= largest; i++) {
        int count = cursor[i];
        if (count < 0) continue;
        id++;
        if (count >= minimum) {
            (*pairs)[g] = id;
            (*pairs)[(size_t)groups + g] = count;
            g++;
            cursor[i] = pos;
            pos += count;
        } else {
            cursor[i] = n;
        }
    }
    if (provisional) {
        for (int i = 0; i < n; i++) {
            int label = provisional[i];
            if (cursor[label] < 0) label = -cursor[label];
            if (cursor[label] != n) pixels[cursor[label]++] = i;
        }
        return groups;
    }
    for (int i = 0; i < n; i++) {
        int64_t label = labels[i];
        if (label < 0 || label > largest) return -1;
        int j = cursor[label];
        if (j == n) continue;
        if (j >= pos) return -1;
        pixels[j] = i;
        cursor[label]++;
    }
    int end = 0;
    for (int i = 0; i < groups; i++) {
        end += (*pairs)[(size_t)groups + i];
        if (cursor[(*pairs)[i]] != end) return -1;
    }
    return groups;
}

static PyObject *reduce_spots(PyObject *args, int from_decoded, int filter_only) {
    PyObject *obj[5], *result = NULL, *ids = NULL, *xy = NULL, *values = NULL;
    Py_buffer v[5] = {{0}};
    int32_t *cursor = NULL, *pixels = NULL, *pairs = NULL;
    int32_t *provisional = NULL;
    int minimum, groups;
    if (from_decoded) {
        if (!PyArg_ParseTuple(args, "OOOOi", &obj[1], &obj[2], &obj[3],
                              &obj[4], &minimum)) return NULL;
    } else if (!PyArg_ParseTuple(args, "OOOOOi", &obj[0], &obj[1], &obj[2],
                                 &obj[3], &obj[4], &minimum)) return NULL;
    int arrays = obj[4] == Py_None ? 4 : 5;
    for (int i = from_decoded; i < arrays; i++) {
        if (PyObject_GetBuffer(obj[i], &v[i], PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
            goto done;
        if (v[i].ndim != (i == 4 ? 3 : 2) || v[i].itemsize != (i ? 4 : 8) ||
            (uintptr_t)v[i].buf % v[i].itemsize ||
            (i == 0 ? (strcmp(v[i].format, "l") && strcmp(v[i].format, "q"))
                    : strcmp(v[i].format, i == 1 ? "i" : "f")) ||
            v[i].shape[v[i].ndim - 2] != v[from_decoded].shape[0] ||
            v[i].shape[v[i].ndim - 1] != v[from_decoded].shape[1]) {
            PyErr_SetString(PyExc_ValueError, "Incompatible spot extraction arrays");
            goto done;
        }
    }
    Py_ssize_t n = v[1].len / 4, bits = arrays == 5 ? v[4].shape[0] : 0;
    if (minimum < 1 || n < 1 || n >= INT32_MAX ||
        n > PY_SSIZE_T_MAX / 16 || bits > PY_SSIZE_T_MAX / (4 * n) - 4) {
        PyErr_SetString(PyExc_ValueError, "Invalid spot dimensions or minimum area");
        goto done;
    }
    cursor = calloc(n + 1, sizeof(int32_t));
    pixels = malloc(n * sizeof(int32_t));
    if (from_decoded) provisional = malloc(n * sizeof(int32_t));
    if (!cursor || !pixels || (from_decoded && !provisional)) {
        PyErr_NoMemory();
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    groups = group_pixels(v[0].buf, v[1].buf, (int)n, (int)v[1].shape[1],
                          minimum, cursor, pixels, &pairs, provisional);
    free(provisional);
    free(cursor);
    provisional = cursor = NULL;
    Py_END_ALLOW_THREADS
    if (groups < 0) {
        if (groups == -2) PyErr_NoMemory();
        else PyErr_SetString(PyExc_ValueError, "Invalid connected component labels");
        goto done;
    }
    /* Byte arrays own the three contiguous column blocks. Python exposes
       them as typed NumPy views, without depending on the NumPy C ABI. */
    Py_ssize_t m = groups;
    ids = PyByteArray_FromStringAndSize(NULL, 3 * m * 4);
    xy = PyByteArray_FromStringAndSize(NULL, 2 * m * 8);
    values = PyByteArray_FromStringAndSize(NULL, ((filter_only ? 2 : 4) + bits) * m * 4);
    if (!ids || !xy || !values) goto done;
    if (groups) {
        int32_t *keys = (int32_t *)PyByteArray_AS_STRING(ids);
        double *coords = (double *)PyByteArray_AS_STRING(xy);
        float *stats = (float *)PyByteArray_AS_STRING(values);
        memcpy(keys, pairs, 2 * m * sizeof(int32_t));
        Py_BEGIN_ALLOW_THREADS
        summarize(pixels, v[1].buf, v[2].buf, v[3].buf, v[4].buf, (int)v[1].shape[1],
                  n, bits, m, keys, coords, stats, filter_only);
        Py_END_ALLOW_THREADS
    }
    result = PyTuple_Pack(3, ids, xy, values);
done:
    free(provisional);
    free(cursor);
    free(pixels);
    free(pairs);
    Py_XDECREF(ids);
    Py_XDECREF(xy);
    Py_XDECREF(values);
    for (int i = 0; i < 5; i++) PyBuffer_Release(&v[i]);
    return result;
}

static PyObject *aggregate(PyObject *self, PyObject *args) {
    return reduce_spots(args, 0, 0);
}

static PyObject *aggregate_decoded(PyObject *self, PyObject *args) {
    return reduce_spots(args, 1, 0);
}

static PyObject *aggregate_filter(PyObject *self, PyObject *args) {
    return reduce_spots(args, 0, 1);
}

static PyObject *aggregate_decoded_filter(PyObject *self, PyObject *args) {
    return reduce_spots(args, 1, 1);
}

static PyMethodDef methods[] = {
    {"aggregate_decoded_filter", aggregate_decoded_filter, METH_VARARGS, "Label and reduce filter summaries."},
    {"aggregate_filter", aggregate_filter, METH_VARARGS, "Reduce labeled filter summaries."},
    {"aggregate_decoded", aggregate_decoded, METH_VARARGS, "Label and reduce a decoded plane."},
    {"aggregate", aggregate, METH_VARARGS, "Group labeled pixels and reduce spot statistics."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_spot_groups", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__spot_groups(void) {
    return PyModule_Create(&module);
}
