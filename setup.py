import os

from setuptools import Extension, setup


# Preserve interpolation and squared-norm rounding across builds.
float_flags = ["/fp:strict"] if os.name == "nt" else ["-O3", "-ffp-contract=off"]
setup(ext_modules=[
    Extension("merlin.util._barcode_rows", ["merlin/util/_barcode_rows.c"],
              extra_compile_args=float_flags, optional=True),
    Extension("merlin.util._spot_fit", ["merlin/util/_spot_fit.c"],
              extra_compile_args=float_flags, optional=True),
    Extension("merlin.util._strip_warp", ["merlin/util/_strip_warp.c"],
              extra_compile_args=float_flags, optional=True),
    Extension("merlin.util._spot_groups", ["merlin/util/_spot_groups.c"],
              extra_compile_args=float_flags, optional=True),
    Extension("merlin.util._sparse_decode", ["merlin/util/_sparse_decode.c"],
              extra_compile_args=float_flags, optional=True),
])
