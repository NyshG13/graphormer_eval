"""Scratch space for the tests and scripts — never the shared ``/tmp``.

The training VM is shared and its ``/tmp`` is swept while jobs are still
running, which showed up as

    FileNotFoundError: .../struct_sparse_pipeline_xxxx/stub_train.py

half-way through a test: the directory had been created, then deleted under
the running process.  Everything temporary therefore lives under
``$REPO/external/tmp``, which is git-ignored and nobody else's to clean.

Import :func:`scratch_dir` instead of calling ``tempfile.mkdtemp`` directly.
Importing this module also points ``TMPDIR`` / ``TEMP`` / ``TMP`` at the same
place, so a library that reaches for the system temp dir on its own — and any
subprocess this one starts — lands there too.
"""

from __future__ import annotations

import os
import tempfile

__all__ = ["repo_root", "scratch_root", "scratch_dir"]


def repo_root() -> str:
    """The repository checkout this file belongs to."""
    here = os.path.dirname(os.path.abspath(__file__))
    # scripts/struct_sparse -> scripts -> graph_exp_new -> new_experiments -> repo
    path = here
    for _ in range(6):
        if os.path.isdir(os.path.join(path, ".git")) or os.path.isfile(
                os.path.join(path, ".git")):          # .git file = worktree
            return path
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    # Not a git checkout (an exported copy, say): fall back to the known depth.
    return os.path.abspath(os.path.join(here, "..", "..", "..", ".."))


def scratch_root() -> str:
    """``$REPO/external/tmp``, created if need be, with TMPDIR pointed at it."""
    root = os.path.join(repo_root(), "external", "tmp")
    os.makedirs(root, exist_ok=True)
    for var in ("TMPDIR", "TEMP", "TMP"):
        os.environ[var] = root
    tempfile.tempdir = root         # anything already holding a reference
    return root


def scratch_dir(prefix: str) -> str:
    """A fresh scratch directory under ``$REPO/external/tmp``.

    The caller still owns it: remove it with ``shutil.rmtree`` when done.
    """
    return tempfile.mkdtemp(prefix=prefix, dir=scratch_root())


# Point the environment at the repo-local scratch space on import, so a plain
# ``tempfile.mkdtemp()`` elsewhere in the process cannot reach /tmp either.
scratch_root()
