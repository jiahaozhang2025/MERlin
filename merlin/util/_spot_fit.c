#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Only the 6 x 6 raw windows used by Optimize. Match the camera dtype,
   interpolation order, scipy.signal.convolve2d tap order and NumPy sums. */
typedef struct {
    const void *pixels;
    int width, height, integer;
    double dx, dy, low, high;
} Plane;

static inline double pixel(const Plane *p, int y, int x) {
    if (x < 0 || y < 0 || x >= p->width || y >= p->height) return 0.;
    size_t i = (size_t)y * p->width + x;
    return p->integer ? ((const uint16_t *)p->pixels)[i] : ((const double *)p->pixels)[i];
}

static void sample(const Plane *p, int x, int y, double *image) {
    if (p->dx == 0. && p->dy == 0.) {
        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 6; c++)
                image[6*r+c] = pixel(p, y+r, x+c);
        return;
    }
    int left[6], right[6];
    double frac[6];
    for (int c = 0; c < 6; c++) {
        double xx = (x+c) + p->dx;
        left[c] = (int)floor(xx);
        right[c] = (int)ceil(xx);
        frac[c] = xx - left[c];
    }
    for (int r = 0; r < 6; r++) {
        double yy = (y+r) + p->dy;
        int top = (int)floor(yy), bottom = (int)ceil(yy);
        double fy = yy - top;
        for (int c = 0; c < 6; c++) {
            int l = left[c], h = right[c];
            double fx = frac[c];
            double a = (1.-fx)*pixel(p, top, l) + fx*pixel(p, top, h);
            double b = (1.-fx)*pixel(p, bottom, l) + fx*pixel(p, bottom, h);
            double z = (1.-fy)*a + fy*b;
            z = z < p->low ? p->low : (z > p->high ? p->high : z);
            image[6*r+c] = p->integer ? (double)(uint16_t)z : z;
        }
    }
}

/* Pairwise reduction along the 25 contiguous gradients, including the tail. */
static inline double sum25(const double *x) {
    double v[8];
    for (int k = 0; k < 8; k++) v[k] = (x[k]+x[k+8])+x[k+16];
    return (((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7])))+x[24];
}

static inline double smooth(const double *u) {
    double acc = 0.;
    for (int r = 2; r >= 0; r--)
        for (int c = 2; c >= 0; c--) acc += u[7*r+c]*(1./9.);
    return acc;
}

/* Return false for exceptional slopes or a singular fit. The caller
   recomputes only these windows with registration.radial_center. */
static int fit(const double *image, double *out) {
    double u[49] = {0}, v[49] = {0};
    double mag[25], gx[25], gy[25], m[25], b[25], x[25], y[25];
    for (int r = 0; r < 5; r++) {
        for (int c = 0; c < 5; c++) {
            int a = 6*r+c, d = 7*(r+1)+1+c;
            u[d] = image[a+1] - image[a+6];
            v[d] = image[a] - image[a+7];
        }
    }
    for (int r = 0; r < 5; r++) {
        for (int c = 0; c < 5; c++) {
            int k = 5*r+c, t = 7*r+c;
            double a = smooth(u+t), d = smooth(v+t);
            if (a == d) return 0;
            x[k] = c-2;
            y[k] = r-2;
            mag[k] = a*a + d*d;
            gx[k] = mag[k]*x[k];
            gy[k] = mag[k]*y[k];
            m[k] = -(d+a)/(a-d);
            b[k] = y[k] - m[k]*x[k];
        }
    }
    double sum = sum25(mag);
    if (sum == 0.) return 0;
    double cx = sum25(gx)/sum, cy = sum25(gy)/sum;
    double w[25], mw[25], mmw[25], mbw[25], bw[25];
    for (int k = 0; k < 25; k++) {
        double dx = x[k]-cx, dy = y[k]-cy;
        double radius = sqrt(dx*dx + dy*dy);
        if (radius == 0.) return 0;
        w[k] = (mag[k]/radius)/(m[k]*m[k]+1.);
        mmw[k] = m[k]*m[k]*w[k];
        mw[k] = m[k]*w[k];
        mbw[k] = m[k]*b[k]*w[k];
        bw[k] = b[k]*w[k];
    }
    double sw = sum25(w), smmw = sum25(mmw), smw = sum25(mw);
    double smbw = sum25(mbw), sbw = sum25(bw);
    double det = smw*smw - smmw*sw;
    if (det == 0.) return 0;
    out[0] = (smbw*sw - smw*sbw)/det + 3.5;
    out[1] = (smbw*smw - smmw*sbw)/det + 3.5;
    return isfinite(out[0]) && isfinite(out[1]);
}

static PyObject *centers(PyObject *self, PyObject *args) {
    PyObject *source, *points, *result = NULL;
    Py_buffer img = {0}, xy = {0};
    Plane p;
    if (!PyArg_ParseTuple(args, "OOdddd", &source, &points, &p.dx, &p.dy, &p.low, &p.high))
        return NULL;
    if (PyObject_GetBuffer(source, &img, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
        return NULL;
    if (PyObject_GetBuffer(points, &xy, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
        goto done;
    p.integer = strcmp(img.format, "H") == 0;
    if (img.ndim != 2 || img.shape[0] < 6 || img.shape[1] < 6 ||
        img.shape[0] > 100000000 || img.shape[1] > 100000000 ||
        (!p.integer && strcmp(img.format, "d") != 0) ||
        img.itemsize != (p.integer ? 2 : 8) || (uintptr_t)img.buf % img.itemsize ||
        xy.ndim != 2 || xy.shape[1] != 2 || strcmp(xy.format, "i") != 0 ||
        xy.itemsize != 4 || (uintptr_t)xy.buf % 4 ||
        xy.shape[0] > PY_SSIZE_T_MAX / (2 * (Py_ssize_t)sizeof(double)) ||
        !isfinite(p.dx) || !isfinite(p.dy) || fabs(p.dx) >= 1.e8 || fabs(p.dy) >= 1.e8 ||
        !isfinite(p.low) || !isfinite(p.high) || p.low > p.high ||
        (p.integer && (p.low < 0. || p.high > 65535.))) {
        PyErr_SetString(PyExc_ValueError, "Invalid image, xy coordinates or translation");
        goto done;
    }
    p.width = (int)img.shape[1];
    p.height = (int)img.shape[0];
    p.pixels = img.buf;
    const int32_t *coords = (const int32_t *)xy.buf;
    result = PyBytes_FromStringAndSize(NULL, xy.shape[0]*2*sizeof(double));
    if (!result) goto done;
    for (Py_ssize_t k = 0; k < xy.shape[0]; k++) {
        int x = coords[2*k], y = coords[2*k+1];
        if (x < 2 || x > p.width-4 || y < 2 || y > p.height-4) {
            Py_CLEAR(result);
            PyErr_SetString(PyExc_ValueError, "Window outside the image");
            goto done;
        }
        double image[36], answer[2];
        sample(&p, x-2, y-2, image);
        if (!fit(image, answer)) answer[0] = answer[1] = NAN;
        memcpy(PyBytes_AS_STRING(result) + k*sizeof(answer), answer, sizeof(answer));
    }
done:
    if (xy.obj) PyBuffer_Release(&xy);
    PyBuffer_Release(&img);
    return result;
}

static PyMethodDef methods[] = {
    {"centers", centers, METH_VARARGS, "Return float64 centers of registered 6 by 6 windows."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_spot_fit", NULL, -1, methods
};

PyMODINIT_FUNC PyInit__spot_fit(void) {
    return PyModule_Create(&module);
}
