"""Headless ``pxr`` (USD) bootstrap.

The foliage generator authors USD/PhysX directly and does **not** need a running
Isaac Sim / Kit application. That keeps ``build_foliage_usd`` and the whole test
suite fast (~70 ms per plant) instead of paying the ~40 s SimulationApp startup.

The catch: this repo's ``pxr`` bindings ship inside the ``isaacsim`` pip package
under ``isaacsim/extscache/omni.usd.libs-*``, which is not on ``sys.path``, and
their extension modules pull in ``libusd_*.so`` / ``libpython3.11.so.1.0``
through ``DT_NEEDED`` entries that the dynamic loader cannot resolve -- normally
that needs ``LD_LIBRARY_PATH``, which is read once at process start.

:func:`ensure_pxr` avoids re-executing the interpreter (which would break
``pytest``, whose output capture the replacement process inherits and discards)
by pre-loading those libraries itself with ``RTLD_GLOBAL``. Once a library is in
the global symbol namespace under its soname, the loader satisfies later
``DT_NEEDED`` references from it instead of searching the filesystem.

Usage -- call before any ``pxr`` import::

    from isaac_so_arm101.assets.foliage_gen.usd_env import ensure_pxr

    ensure_pxr()
    from pxr import Usd, UsdGeom  # noqa: E402
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import sysconfig
from pathlib import Path

# extscache packages carrying the USD python bindings we author with.
_EXTSCACHE_PATTERNS = (
    "omni.usd.libs-*",  # Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf, Vt
    "omni.usd.schema.physx-*",  # PhysxSchema
)

# Deliberately narrow. Pre-loading *every* .so in these directories aborts the
# process: MaterialX ships both plain and version-suffixed sonames, and loading
# both raises "A type with name 'none' is already registered". These are the
# core USD libs plus the only third-party deps they need, and nothing here has a
# duplicate-registration problem.
_PRELOAD_PATTERNS = (
    "libusd_*.so",
    "libusdPhysics*.so",
    "libphysx*.so",
    "libboost_python311.so*",
    "libtbb.so*",
    "libtbbmalloc.so*",
)

_bootstrapped = False


def _extscache_dir() -> Path | None:
    """Locate ``isaacsim/extscache`` in the active environment."""
    try:
        import isaacsim  # noqa: PLC0415
    except ImportError:
        return None
    for entry in isaacsim.__path__:
        candidate = Path(entry) / "extscache"
        if candidate.is_dir():
            return candidate
    return None


def _binding_dirs(extscache: Path) -> list[Path]:
    """Resolve each pattern to a concrete versioned directory."""
    dirs: list[Path] = []
    for pattern in _EXTSCACHE_PATTERNS:
        # Version suffixes are pinned by the isaacsim wheel; glob so a version
        # bump does not silently break the bootstrap. Newest wins if several.
        matches = sorted(glob.glob(str(extscache / pattern)))
        if not matches:
            raise RuntimeError(
                f"No isaacsim extscache directory matched {pattern!r} under {extscache}. "
                "The isaacsim wheel layout may have changed; update _EXTSCACHE_PATTERNS."
            )
        dirs.append(Path(matches[-1]))
    return dirs


def _libpython() -> Path | None:
    """Path to ``libpython3.X.so.1.0``, if this interpreter ships one."""
    ldlib = sysconfig.get_config_var("LDLIBRARY") or ""
    if not ldlib:
        return None
    for key in ("LIBDIR", "LIBPL"):
        libdir = sysconfig.get_config_var(key)
        if libdir and (Path(libdir) / ldlib).exists():
            return Path(libdir) / ldlib
    return None


def _preload(paths: list[str]) -> list[str]:
    """``RTLD_GLOBAL``-load ``paths``, retrying to satisfy inter-dependencies.

    Load order matters (a lib may need one not yet loaded), so sweep repeatedly
    until a full pass makes no progress. Returns whatever never resolved.
    """
    pending = list(paths)
    while pending:
        failed = []
        for path in pending:
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(path)
        if len(failed) == len(pending):  # a full pass with no progress
            return failed
        pending = failed
    return []


def ensure_pxr() -> None:
    """Make ``from pxr import ...`` work in this process.

    No-op when ``pxr`` already imports (inside Isaac Sim, or on a repeat call).
    Raises :class:`RuntimeError` if the bindings cannot be located.
    """
    global _bootstrapped
    try:
        import pxr  # noqa: F401, PLC0415

        return
    except ImportError:
        pass

    if _bootstrapped:
        raise RuntimeError(
            "The USD bootstrap ran but 'pxr' still will not import. Run inside the "
            "isaac_so_arm101 uv environment (`uv run ...`), which provides the "
            "isaacsim wheel that carries the USD python bindings."
        )
    _bootstrapped = True

    extscache = _extscache_dir()
    if extscache is None:
        raise RuntimeError(
            "Neither 'pxr' nor 'isaacsim' is importable. Run inside the "
            "isaac_so_arm101 uv environment (`uv run ...`)."
        )
    binding_dirs = _binding_dirs(extscache)

    # MUST precede loading the libs: codeless schemas (PhysxSchema among them)
    # resolve their prim definitions through the Plug registry, which reads this
    # variable during libusd_tf static initialisation. Set it afterwards and every
    # UsdPhysics/PhysxSchema call fails with "Failed to find plugin for schema
    # type PhysxSchema...".
    plugin_infos = [
        p
        for d in binding_dirs
        for p in sorted(glob.glob(str(d / "plugins" / "*" / "resources" / "plugInfo.json")))
    ]
    if plugin_infos:
        existing = os.environ.get("PXR_PLUGINPATH_NAME")
        os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(
            [*plugin_infos, *([existing] if existing else [])]
        )

    libpython = _libpython()
    if libpython is not None:
        ctypes.CDLL(str(libpython), mode=ctypes.RTLD_GLOBAL)

    unresolved = _preload(
        [
            so
            for d in binding_dirs
            for pattern in _PRELOAD_PATTERNS
            for so in sorted(glob.glob(str(d / "bin" / pattern)))
        ]
    )
    if unresolved:
        raise RuntimeError(
            "Could not pre-load the USD shared libraries: "
            f"{[Path(p).name for p in unresolved]}. "
            "Try running with LD_LIBRARY_PATH pointing at "
            f"{[str(d / 'bin') for d in binding_dirs]}."
        )

    for d in binding_dirs:
        sys.path.insert(0, str(d))

    import pxr  # noqa: F401, PLC0415
