"""Small shims for tensor APIs whose signatures differ across torch versions.

The training VM runs **torch 1.13.1 / Python 3.10.12 / CUDA 11.7**, while local
development happens on torch 2.x.  A few reductions gained multi-dimensional
``dim`` support only in torch 2.0, so code written against the newer signature
raises ``TypeError`` on the VM:

    TypeError: any() received an invalid combination of arguments -
      got (dim=tuple)

Use :func:`any_dims` / :func:`all_dims` instead of ``x.any(dim=(..., ...))``.
Both are exact drop-in replacements: same result, same dtype, same gradient
behaviour (these are boolean reductions, so there is no gradient), on every
torch version from 1.13 upward.

Placed flat alongside ``data.py`` / ``metrics.py`` to match this package's
existing module layout, and deliberately **not** under a directory named
``utils``: a regular ``utils`` package installed in site-packages would shadow
a repo-local namespace directory of the same name regardless of ``sys.path``
order (the same failure mode that broke ``scripts.struct_sparse`` on the VM).
``torch_compat`` is a far less common name on PyPI.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Union

import torch

__all__ = ["any_dims", "all_dims", "version_banner"]

Dims = Union[int, Sequence[int]]


def _normalise(dims: Dims, ndim: int) -> list:
    if isinstance(dims, int):
        dims = (dims,)
    if not isinstance(dims, Iterable):
        raise TypeError(f"dims must be an int or a sequence of ints, got {dims!r}")
    norm = [d % ndim for d in dims]
    if len(set(norm)) != len(norm):
        raise ValueError(f"duplicate dimensions in {dims!r} for a {ndim}-d tensor")
    # Reduce from the highest dim downward so earlier reductions do not shift
    # the indices of the dims still to be reduced.
    return sorted(norm, reverse=True)


def any_dims(x: torch.Tensor, dims: Dims, keepdim: bool = False) -> torch.Tensor:
    """``x.any(dim=dims)`` that also works on torch 1.13.

    Reduces over several dimensions by applying single-dim ``any`` repeatedly,
    which every supported torch version accepts.
    """
    for d in _normalise(dims, x.dim()):
        x = x.any(dim=d, keepdim=keepdim)
    return x


def all_dims(x: torch.Tensor, dims: Dims, keepdim: bool = False) -> torch.Tensor:
    """``x.all(dim=dims)`` that also works on torch 1.13."""
    for d in _normalise(dims, x.dim()):
        x = x.all(dim=d, keepdim=keepdim)
    return x


def version_banner() -> str:
    """One-line ``python / torch / cuda`` summary, for logs and progress files."""
    import platform

    cuda = torch.version.cuda or "none"
    if torch.cuda.is_available():
        try:
            dev = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover - driver hiccups should not kill a run
            dev = "unknown"
        gpu = f" | gpu {dev}"
    else:
        gpu = " | gpu none"
    return (
        f"python {platform.python_version()} | torch {torch.__version__} "
        f"| cuda {cuda}{gpu}"
    )
