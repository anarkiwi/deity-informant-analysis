"""Boolean address masks over an explicitly sized space."""

from __future__ import annotations

from operator import index

import numpy as np


def runs(bits):
    """``[(start, length)]`` of the runs of True in ``bits``."""
    edges = np.flatnonzero(np.diff(np.asarray(bits, bool), prepend=False, append=False))
    return [(int(lo), int(hi - lo)) for lo, hi in edges.reshape(-1, 2)]


def hull(bits):
    """``(lo, hi)``, ``hi`` exclusive: the least span holding every True of ``bits``, ``(0, 0)``
    when there is none."""
    at = np.flatnonzero(bits)
    return (int(at[0]), int(at[-1]) + 1) if len(at) else (0, 0)


def within(addr, spans):
    """Whether ``addr`` lies in one of ``spans`` (``[(lo, hi)]``, ``hi`` exclusive)."""
    return any(lo <= addr < hi for lo, hi in spans)


def mask(spans=(), closed=False, at=(), out=None, *, size=None):
    """Set individual addresses and spans in a supplied mask or a new one of length size.

    Span ends are exclusive unless closed is true. Split wrapped spans at the
    address space boundary before calling.
    """
    if out is None:
        if size is None:
            raise ValueError("supply size or out")
        out = np.zeros(size, dtype=bool)
    elif out.ndim != 1 or out.dtype != bool or (size is not None and size != len(out)):
        raise ValueError("incompatible output mask")
    for lo, hi in spans:
        end = index(hi) + closed
        if not 0 <= lo <= end <= len(out):
            raise ValueError("span outside mask")
        out[lo:end] = True
    indices = at if isinstance(at, np.ndarray) else np.fromiter(at, np.intp)
    if indices.dtype.kind == "i" and np.any(indices < 0):
        raise ValueError("negative mask address")
    out[indices] = True
    return out
