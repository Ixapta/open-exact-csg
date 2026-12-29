"""Builds the native exact boolean engine and calls it through ctypes."""

import ctypes
import os
import platform
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from open_exact_csg.exact_oracle import Mesh, Operation

_NATIVE_SENTINEL = Path("src/oecsg_engine.cpp")  # a folder that has it is a native root
# Relative to the native root. A build without one of them would not be the shipped engine.
_REQUIRED_NATIVE_HEADERS: tuple[str, ...] = ("include/open_exact_csg_abi.h",
                                             "src/v5/oecsg_v5_exact.hpp",
                                             "src/v5/oecsg_v5_tables.hpp",
                                             "src/v5/oecsg_v5_bvh.hpp",
                                             "src/v5/oecsg_v5_tri_stitch.hpp",
                                             "src/v5/oecsg_v5_intersect.hpp",
                                             "src/v5/oecsg_v5_pipeline.hpp")
# What the engine is made of, as patterns for its code without comments.
_V5_PARTS: dict[str, str] = {
    "<immintrin.h>": r"#include <immintrin\.h>",
    "__m256d": r"\b__m256d \w+ =",
    "_mm256_cmp_pd": r"\b_mm256_cmp_pd\(",
    "_mm_cmple_ps": r"\b_mm_cmple_ps\(",
    "FlatEdgeTable": r"\bstruct FlatEdgeTable\b",
    "FlatPointTable": r"\bstruct FlatPointTable\b",
    "BVH5::traverse_dual_par": r"\bBVH5::traverse_dual_par\(",
    "SloanScratch": r"\bstruct SloanScratch\b",
    "CompactKept": r"\bstruct CompactKept\b",
    "Vertex-CSR HalfAdj": r"\bstd::vector<HalfAdj> csr\(",
    "call of oecsg::boolean_v5": r"\boecsg::boolean_v5\(",
}


class BuildSystem(StrEnum):
    DIRECT_CXX = "direct_cxx"
    CMAKE = "cmake"


# In the order of the C enum.
NativeStatus = StrEnum("NativeStatus", "OK BAD_ARG DEGENERATE RANGE INTERNAL NO_MEMORY")


class NativeEngineError(RuntimeError):
    """The first argument is the NativeStatus."""


@dataclass(frozen=True)
class NativeEngineConfig:
    threads: int = 1

    def __post_init__(self) -> None:
        if type(self.threads) is not int:
            raise TypeError("threads must be an int")
        if self.threads not in range(1, 17):
            raise ValueError("threads must be from 1 to 16")


@dataclass(frozen=True)
class NativeStats:
    bvh_cand_pairs: int
    true_int_pairs: int
    active_tris_a: int
    active_tris_b: int
    ray_queries: int
    contacts_split: int
    scale_shift: int


@dataclass(frozen=True)
class NativeBooleanResult:
    vertices: np.ndarray
    faces: np.ndarray
    stats: NativeStats
    threads: int
    library_path: Path


class _Mesh(ctypes.Structure):  # both mesh structs of the ABI
    _fields_ = [("verts", ctypes.POINTER(ctypes.c_double)), ("num_verts", ctypes.c_uint32),
                ("faces", ctypes.POINTER(ctypes.c_uint32)), ("num_faces", ctypes.c_uint32)]


_Stats = ctypes.c_int64 * 7


def _run(*argv) -> str:
    return subprocess.run(argv, stdout=subprocess.PIPE, text=True, input="", check=True).stdout


def _resolve_native_root(module_file: Path | str | None = None) -> Path:
    """The native sources of the checkout that has this module, or else those in the package."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    checkout = origin.parents[2] / "native"
    return checkout if (checkout / _NATIVE_SENTINEL).is_file() else origin.parent / "_native"


def audit_v5_sources(native_root: Path | None = None) -> tuple[str, ...]:
    """What keeps the C++ sources from being the v5 engine. Empty if nothing does."""
    root = _resolve_native_root() if native_root is None else Path(native_root).resolve()
    paths = (root / _NATIVE_SENTINEL, *sorted((root / "src/v5").glob("*.hpp")))
    texts = {path.relative_to(root).as_posix(): path.read_text(encoding="utf-8") for path in paths}
    maps = [f"{name} uses std::map" for name, text in texts.items()
            if re.search(r"\bstd\s*::\s*(multi)?map\b|#\s*include\s*<map>", text)]
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", "\n".join(texts.values()), flags=re.DOTALL)
    return (*maps, *(f"the sources have no {part}" for part, pattern in _V5_PARTS.items()
                     if not re.search(pattern, code)))


def build_native_library(build_system: BuildSystem = BuildSystem.DIRECT_CXX, opt_level: int = 3,
                         native_root: Path | None = None) -> Path:
    """Compile into a directory under TMPDIR named after the hash of all inputs."""
    system = BuildSystem(build_system)
    if opt_level not in range(4):
        raise ValueError("opt_level must be from 0 to 3")
    root = _resolve_native_root() if native_root is None else Path(native_root).resolve()
    for rel in _REQUIRED_NATIVE_HEADERS:
        if not (root / rel).is_file():
            raise FileNotFoundError(f"missing native header: {rel}")
    compiler = shutil.which("c++")
    if compiler is None:
        raise FileNotFoundError("c++ is not on the PATH")
    flags, macros = [f"-O{opt_level}"], ""
    if platform.machine() in ("x86_64", "AMD64"):
        macros = _run(compiler, "-march=native", "-dM", "-E", "-x", "c++", "-")
    if "__AVX2__" in macros:
        flags.append("-march=native")
    files = [(p.relative_to(root).as_posix(), p.read_bytes()) for p in sorted(root.rglob("*.*"))]
    # The macros are for the processor: a library built for one may not run on another.
    inputs = (system, _run(compiler, "--version"), flags, macros, files)
    key = sha256(repr(inputs).encode()).hexdigest()
    home = Path(tempfile.gettempdir()).resolve() / f"open-exact-csg-{key}"
    if home.is_relative_to(root):
        raise RuntimeError("TMPDIR is in the native sources")
    home.mkdir(mode=0o700, exist_ok=True)
    if home.stat().st_uid != os.getuid():
        raise PermissionError(f"{home} belongs to another user")
    library = home / "libopen_exact_csg.so"
    if library.exists():
        return library
    with tempfile.TemporaryDirectory(dir=home) as scratch:
        made = Path(scratch, library.name)
        if system is BuildSystem.CMAKE:
            _run("cmake", "-S", root, "-B", scratch, f"-DCMAKE_CXX_COMPILER={compiler}",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DOECSG_OPT_LEVEL={opt_level}")
            _run("cmake", "--build", scratch, "--target", "open_exact_csg")
        else:
            _run(compiler, "-std=c++20", *flags, "-fPIC", "-shared", "-pthread",
                 root / "src/oecsg_engine.cpp", "-o", made)
        made.replace(library)  # atomic, so builders may race
    return library


_default_library = cache(build_native_library)


@cache
def _load(path: Path) -> ctypes.CDLL:
    library, mesh = ctypes.CDLL(path), ctypes.POINTER(_Mesh)
    library.oecsg_boolean.argtypes = [mesh, mesh, ctypes.c_int32, ctypes.c_int32, mesh,
                                      ctypes.POINTER(_Stats)]
    library.oecsg_mesh_free.argtypes = [mesh]
    if library.oecsg_abi_version() != 1:
        raise OSError(f"{path} has another ABI version")
    return library


def _checked(verts, faces) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = np.asarray(verts), np.asarray(faces)
    for array, kinds in ((verts, "iuf"), (faces, "iu")):
        if array.shape[1:] != (3,):
            raise ValueError(f"expected shape (n, 3), not {array.shape}")
        if array.dtype.kind not in kinds:
            raise TypeError(f"unexpected type {array.dtype}")
    verts = np.ascontiguousarray(verts, np.float64)
    if not np.isfinite(verts).all():
        raise ValueError("vertices must be finite")
    if faces.size and not 0 <= int(faces.min()) <= int(faces.max()) < len(verts):
        raise ValueError("a face index is out of range")
    return verts, np.ascontiguousarray(faces, np.uint32)


def _view(verts, faces) -> _Mesh:
    return _Mesh(np.ctypeslib.as_ctypes(verts.ravel()), len(verts),
                 np.ctypeslib.as_ctypes(faces.ravel()), len(faces))


def boolean_native(verts_a, faces_a, verts_b, faces_b, op: Operation | str, *, threads: int = 1,
                   library_path: Path | str | None = None) -> NativeBooleanResult:
    """Boolean of two closed meshes. Invalid arguments raise before the native call."""
    config, code = NativeEngineConfig(threads), list(Operation).index(Operation(op))
    a, b = _checked(verts_a, faces_a), _checked(verts_b, faces_b)
    path = _default_library() if library_path is None else Path(library_path).resolve()
    library, out, stats = _load(path), _Mesh(), _Stats()
    try:
        status = library.oecsg_boolean(_view(*a), _view(*b), code, config.threads, out, stats)
        if status:
            raise NativeEngineError(list(NativeStatus)[status], "native boolean failed")
        verts = np.ctypeslib.as_array(out.verts, (out.num_verts, 3)).copy()
        faces = np.ctypeslib.as_array(out.faces, (out.num_faces, 3)).copy()
    finally:
        library.oecsg_mesh_free(out)
    return NativeBooleanResult(verts, faces, NativeStats(*stats), threads, path)


def evaluate_boolean_native(mesh_a: Mesh, mesh_b: Mesh, op: Operation | str, *, threads: int = 1,
                            library_path: Path | str | None = None) -> tuple[Mesh, NativeStats]:
    """The same for rational meshes, with fractions rounded to doubles."""
    arrays = [np.array(rows, kind) if len(rows) else np.empty((0, 3), int)
              for m in (mesh_a, mesh_b) for rows, kind in ((m.vertices, float), (m.faces, None))]
    result = boolean_native(*arrays, op, threads=threads, library_path=library_path)
    mesh = Mesh(*(tuple(map(tuple, a.tolist())) for a in (result.vertices, result.faces)))
    return mesh, result.stats
