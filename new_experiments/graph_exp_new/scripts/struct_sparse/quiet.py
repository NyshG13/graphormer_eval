"""Hide the dataset loader's debug banners while the tests run.

``data.py`` and ``models.py`` print unconditional debug lines on every call —

    Returning =================  Peptides-struct
    Returning INFO ========================  {...}
    TRANSFORMS ==========  None
    IN DIM NODE ENCODER = ====================  9

— which bury a test's own pass/fail lines.  Those modules are shared with every
other experiment in this repo, so this branch does not touch them: instead the
tests install a line filter on ``sys.stdout`` that drops exactly those banners
and passes everything else through unchanged.

Nothing about the loader's behaviour changes — only which of its lines reach
the terminal — and the filter is a test-time convenience, never imported by the
trainer.  Set ``STRUCT_SPARSE_VERBOSE=1`` to see the banners anyway.
"""

from __future__ import annotations

import os
import re
import sys
from contextlib import contextmanager

__all__ = ["quiet_loader", "install_loader_filter"]

# A banner is a line with a run of '=' in it emitted by data.py / models.py.
# Anchoring on the known prefixes keeps genuine output (including any '='
# separator a test prints itself) visible.
_BANNER = re.compile(
    r"^\s*(Returning|RETURning|OUT DIM RETURNED|INFO NODE ENCODER"
    r"|IN DIM NODE ENCODER|TRANSFORMS|Loading|Computing|Cached|Using cached)"
    r".*={4,}"
)


class _LineFilter:
    """A write-through ``sys.stdout`` proxy that drops matching lines."""

    def __init__(self, stream):
        self._stream = stream
        self._buf = ""
        self.dropped = 0

    def write(self, text: str) -> int:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if _BANNER.match(line):
                self.dropped += 1
            else:
                self._stream.write(line + "\n")
        return len(text)

    def flush(self) -> None:
        # Keep a partial line buffered: the rest of it may still match.
        self._stream.flush()

    def close(self) -> None:          # pragma: no cover - never closed in tests
        self.drain()

    def drain(self) -> None:
        """Emit whatever partial line is still buffered."""
        if self._buf:
            self._stream.write(self._buf)
            self._buf = ""
        self._stream.flush()

    def __getattr__(self, name):      # isatty, encoding, fileno, …
        return getattr(self._stream, name)


@contextmanager
def quiet_loader():
    """Drop the loader's debug banners from stdout inside this block."""
    if os.environ.get("STRUCT_SPARSE_VERBOSE"):
        yield None
        return
    proxy = _LineFilter(sys.stdout)
    sys.stdout = proxy
    try:
        yield proxy
    finally:
        proxy.drain()
        sys.stdout = proxy._stream
        if proxy.dropped:
            print(f"  ({proxy.dropped} dataset-loader debug lines hidden; "
                  f"STRUCT_SPARSE_VERBOSE=1 to show them)")


def install_loader_filter():
    """Non-context form, for a test's ``main()``: returns the proxy or None."""
    if os.environ.get("STRUCT_SPARSE_VERBOSE"):
        return None
    proxy = _LineFilter(sys.stdout)
    sys.stdout = proxy
    return proxy
