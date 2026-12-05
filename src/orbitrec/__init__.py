"""orbitrec: numerical tools for orbit recovery / multi-reference alignment with localized moments.

Currently implemented for the cyclic shift group Z_d acting on R^d (the MRA model).

Modules
-------
group     orbit, reflection, FFT cross-correlation, sampling from the MRA model
windows   closed-form window responses psi / Psi of the Gaussian-mixture view
fisher    Fisher information of MRA: identity of Theorem 1, REM quadrature, spectra
highdim   localization along the orbit vs ball windows vs moments of degree <= 3 (large d)
numerics  softmax_rows, logsumexp
"""
from . import fisher, group, highdim, numerics, windows
from .group import dist_orbit, orbit, reflect, sample, xcorr
from .windows import Psi, psi, psi_many

__version__ = "0.1.0"

__all__ = [
    "Psi", "dist_orbit", "fisher", "group", "highdim", "numerics", "orbit",
    "psi", "psi_many", "reflect", "sample", "windows", "xcorr",
]
