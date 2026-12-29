"""Exact booleans for the meshes of other libraries, and the fluent ExactMesh.

Foreign meshes are recognised by their attributes alone, so no optional library is ever imported.

The engine rounds the operands of every step to a dyadic grid of about 26 bits per coordinate
(NativeStats.scale_shift). On that grid the result is exact, rounded to doubles; off it, the volume
has a relative error near 1e-8. That includes the vertices one step of a chain passes to the next.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from functools import partialmethod, reduce
from hashlib import sha256
from inspect import signature
from pathlib import Path
from typing import Any, Self

import numpy as np

from open_exact_csg.exact_oracle import Mesh, Operation
from open_exact_csg.native_engine import NativeStats, _checked, boolean_native

LibraryPath = Path | str | None


class MeshAdapterKind(StrEnum):
    RAW_ARRAYS = "raw_arrays"
    EXACT_MESH = "exact_mesh"
    RATIONAL_MESH = "rational_mesh"
    TRIMESH = "trimesh"
    OPEN3D = "open3d"


class ReturnMeshPolicy(StrEnum):
    PRESERVE_INPUT = "preserve_input"  # the container type of the first mesh
    EXACT_MESH = "exact_mesh"
    RAW_ARRAYS = "raw_arrays"


_PRESERVE = ReturnMeshPolicy.PRESERVE_INPUT


@dataclass(frozen=True, eq=False)
class MeshArrayView:
    """Arrays as in ExactMesh, but they may share memory with the source mesh."""

    vertices: np.ndarray
    faces: np.ndarray
    kind: MeshAdapterKind
    source_type: type


@dataclass(frozen=True, eq=False)
class ExactMesh:
    """Immutable triangle mesh. The arrays are validated, copied and made read-only."""

    vertices: np.ndarray  # (n, 3) float64
    faces: np.ndarray  # (m, 3) uint32, counter-clockwise seen from outside
    stats: NativeStats | None = None  # of the boolean that made this mesh

    def __post_init__(self) -> None:
        for name, array in zip(("vertices", "faces"), _checked(self.vertices, self.faces)):
            owned = np.array(array, order="C")
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)

    @classmethod
    def from_mesh(cls, obj: Any) -> Self:
        if isinstance(obj, cls):
            return obj
        view = extract_mesh_arrays(obj)
        return cls(view.vertices, view.faces)

    @property
    def num_vertices(self) -> int:
        return len(self.vertices)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def is_empty(self) -> bool:
        return self.num_faces == 0

    @property
    def volume(self) -> float:
        """Signed sum of the tetrahedra from the first vertex to every face."""
        if self.is_empty:
            return 0.0
        a, b, c = np.moveaxis(self.vertices[self.faces] - self.vertices[0], 1, 0)
        return float((a * np.cross(b, c)).sum() / 6)

    @property
    def bounds(self) -> np.ndarray | None:
        """Lowest and highest corner of the faces, or None if there are none."""
        if self.is_empty:
            return None
        corners = self.vertices[self.faces.ravel()]
        return np.stack([corners.min(axis=0), corners.max(axis=0)])

    def sha256_digest(self) -> str:
        arrays = self.vertices.astype("<f8").tobytes() + self.faces.astype("<u4").tobytes()
        return sha256(f"{self.num_vertices} {self.num_faces}\n".encode() + arrays).hexdigest()

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Writable copies."""
        return self.vertices.copy(), self.faces.copy()

    def to_rational_mesh(self) -> Mesh:
        return Mesh(*(tuple(map(tuple, a.tolist())) for a in (self.vertices, self.faces)))

    def _combine(self, op: Operation, other: Any, *, threads: int = 1,
                 library_path: LibraryPath = None) -> Self:
        # Copies, because ctypes refuses read-only arrays.
        arrays = *self.to_arrays(), *ExactMesh.from_mesh(other).to_arrays()
        result = boolean_native(*arrays, op, threads=threads, library_path=library_path)
        return type(self)(result.vertices, result.faces, result.stats)

    __add__ = union = partialmethod(_combine, Operation.UNION)
    __and__ = intersection = partialmethod(_combine, Operation.INTERSECTION)
    __sub__ = difference = partialmethod(_combine, Operation.DIFFERENCE)
    __xor__ = symmetric_difference = partialmethod(_combine, Operation.SYMMETRIC_DIFFERENCE)


def _rational_arrays(mesh: Mesh) -> tuple:
    """Fractions are rounded to doubles; an empty tuple still has three columns."""
    return tuple(np.array(rows, kind) if len(rows) else np.empty((0, 3), int)
                 for rows, kind in ((mesh.vertices, float), (mesh.faces, None)))


def extract_mesh_arrays(mesh_obj: Any) -> MeshArrayView:
    """Raise TypeError or ValueError unless this is a finite, in-range triangle mesh."""
    if isinstance(mesh_obj, ExactMesh):
        kind, arrays = MeshAdapterKind.EXACT_MESH, (mesh_obj.vertices, mesh_obj.faces)
    elif isinstance(mesh_obj, Mesh):  # itself a tuple, so it goes first
        kind, arrays = MeshAdapterKind.RATIONAL_MESH, _rational_arrays(mesh_obj)
    elif isinstance(mesh_obj, tuple):
        if len(mesh_obj) != 2:
            raise ValueError(f"expected (vertices, faces), not a tuple of {len(mesh_obj)}")
        kind, arrays = MeshAdapterKind.RAW_ARRAYS, mesh_obj
    elif hasattr(mesh_obj, "vertices") and hasattr(mesh_obj, "faces"):
        kind, arrays = MeshAdapterKind.TRIMESH, (mesh_obj.vertices, mesh_obj.faces)
    elif hasattr(mesh_obj, "vertices") and hasattr(mesh_obj, "triangles"):
        kind, arrays = MeshAdapterKind.OPEN3D, (mesh_obj.vertices, mesh_obj.triangles)
    else:
        raise TypeError(f"{type(mesh_obj).__name__} is not a supported mesh")
    return MeshArrayView(*_checked(*arrays), kind, type(mesh_obj))


def _like(container, array):
    """Open3D properties only take their own vector types."""
    return array if isinstance(container, np.ndarray) else type(container)(array)


def _rebuild(source, kind, result):
    vertices, faces = result.to_arrays()
    if kind is MeshAdapterKind.RAW_ARRAYS:
        return vertices, faces
    if kind is MeshAdapterKind.EXACT_MESH:
        return result
    if kind is MeshAdapterKind.RATIONAL_MESH:
        return result.to_rational_mesh()
    container = type(source)
    if kind is MeshAdapterKind.TRIMESH:
        # Processing would weld the vertices that keep touching sheets apart.
        options = {"process": False} if "process" in signature(container).parameters else {}
        return container(vertices=vertices, faces=faces, **options)
    mesh = container()
    mesh.vertices = _like(source.vertices, vertices)
    mesh.triangles = _like(source.triangles, faces.astype(np.int32))
    return mesh


def _fold(meshes, op, threads, return_policy, library_path):
    policy, sources = ReturnMeshPolicy(return_policy), list(meshes)
    if len(sources) < 2:
        raise ValueError(f"a boolean needs at least 2 meshes, not {len(sources)}")
    views = [extract_mesh_arrays(source) for source in sources]  # all, before any native call
    first, *others = (ExactMesh(view.vertices, view.faces) for view in views)
    result = reduce(lambda a, b: a._combine(op, b, threads=threads, library_path=library_path),
                    others, first)
    kind = views[0].kind if policy is _PRESERVE else MeshAdapterKind(policy)
    return _rebuild(sources[0], kind, result)


def boolean_union(
        meshes: Iterable, *, threads: int = 1, return_policy: ReturnMeshPolicy = _PRESERVE,
        library_path: LibraryPath = None) -> Any:
    """Union of two or more meshes."""
    return _fold(meshes, Operation.UNION, threads, return_policy, library_path)


def boolean_intersection(
        meshes: Iterable, *, threads: int = 1, return_policy: ReturnMeshPolicy = _PRESERVE,
        library_path: LibraryPath = None) -> Any:
    """Intersection of two or more meshes."""
    return _fold(meshes, Operation.INTERSECTION, threads, return_policy, library_path)


def boolean_difference(
        meshes: Iterable, *, threads: int = 1, return_policy: ReturnMeshPolicy = _PRESERVE,
        library_path: LibraryPath = None) -> Any:
    """The first mesh minus every later one."""
    return _fold(meshes, Operation.DIFFERENCE, threads, return_policy, library_path)


def boolean_symmetric_difference(
        mesh_a: Any, mesh_b: Any, *, threads: int = 1, return_policy: ReturnMeshPolicy = _PRESERVE,
        library_path: LibraryPath = None) -> Any:
    return _fold((mesh_a, mesh_b), Operation.SYMMETRIC_DIFFERENCE, threads, return_policy,
                 library_path)
