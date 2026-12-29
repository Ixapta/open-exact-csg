"""Deterministic fixtures and benchmark descriptors.

Expected values are worked out by hand, never copied from an engine. Coordinates stay within
2**20, so binary32 holds them exactly.
"""

import re
from fractions import Fraction
from hashlib import sha256
from itertools import product
from typing import NamedTuple

from open_exact_csg.exact_oracle import CsgNode, Mesh, Operation
from open_exact_csg.mesh_verifier import ContactFlag, Expectation, codes

TERRAIN_STEPS = 223


class Fixture(NamedTuple):
    fixture_id: str
    operands: tuple
    operation: Operation
    expected: Expectation

    @property
    def tree(self) -> CsgNode:
        return CsgNode(self.operation, self.operands)


class FixtureCatalog(NamedTuple):
    fixtures: tuple
    guards: tuple  # (invalid mesh, reason code) pairs


class CarvingChain(NamedTuple):
    label: str
    block: tuple
    cutters: tuple

    @property
    def tree(self) -> CsgNode:
        boxes = (self.block, *self.cutters)
        return CsgNode(Operation.DIFFERENCE, tuple(box_mesh(*b) for b in boxes))


def box_mesh(low: tuple, high: tuple) -> Mesh:
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    faces = tuple(tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d)))
    return Mesh(tuple(product(*zip(low, high))), faces)


def tetrahedron(x, y, z) -> Mesh:
    return Mesh(((0, 0, 0), (x, 0, 0), (0, y, 0), (0, 0, z)),
                ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))


def weld(*meshes: Mesh) -> Mesh:
    index = {}
    faces = tuple(tuple(index.setdefault(m.vertices[i], len(index)) for i in f)
                  for m in meshes for f in m.faces)
    return Mesh(tuple(index), faces)


def _cube(low, high):
    return box_mesh((low,) * 3, (high,) * 3)


def _truth(volume, area, components=1, genus=0, contact=ContactFlag.ABSENT, root_three=0):
    terms = ((1, Fraction(area)), (3, Fraction(root_three)))
    area = tuple(term for term in terms if term[1])
    return Expectation(Fraction(volume), area, components, genus, contact)


def _rows():
    """(name, operands, truths), with truths in the order of Operation."""
    touch = ContactFlag.PRESENT
    empty, small, whole = _truth(0, 0, 0), _truth(8, 24), _truth(64, 96)
    slab, shell, ell = _truth(32, 64), _truth(208, 240, 2), _truth(80, 120)
    apart, touching = _truth(16, 48, 2), _truth(16, 48, 2, 0, touch)
    return (
        ("overlapping-cubes", (_cube(0, 4), _cube(2, 6)),
         (_truth(120, 168), small, _truth(56, 96), _truth(112, 192, 2, 0, touch))),
        ("coplanar-overlap", (_cube(0, 4), box_mesh((2, 0, 0), (6, 4, 4))),
         (_truth(96, 128), slab, slab, _truth(64, 128, 2))),
        ("nested-shells", (_cube(0, 6), _cube(2, 4)), (_truth(216, 216), small, shell, shell)),
        ("through-hole", (_cube(0, 6), box_mesh((2, 2, -1), (4, 4, 7))),
         (_truth(224, 232), _truth(24, 56), _truth(192, 256, 1, 1),
          _truth(200, 288, 3, 1, touch))),
        ("shared-edge", (_cube(0, 2), box_mesh((2, 2, 0), (4, 4, 2))),
         (touching, empty, small, touching)),
        ("shared-vertex", (_cube(0, 2), _cube(2, 4)), (touching, empty, small, touching)),
        ("t-junction", (_cube(0, 4), box_mesh((4, 0, 0), (6, 2, 4))), (ell, empty, whole, ell)),
        ("oblique-corner", (tetrahedron(6, 6, 6), _cube(0, 3)),
         (_truth("81/2", "135/2", root_three="27/2"), _truth("45/2", "81/2", root_three="9/2"),
          _truth("27/2", "81/2", 3, 0, touch, "27/2"), _truth(18, 54, 4, 0, touch, 18))),
        ("rational-vertices", (tetrahedron(2, 3, 5), box_mesh((1, -1, -1), (3, 4, 6))),
         (_truth("595/8", "547/4"), _truth("5/8", "25/4"), _truth("35/8", "45/2"),
          _truth("295/4", 143, 2, 0, touch))),
        ("identical", (_cube(0, 4), _cube(0, 4)), (whole, whole, empty, empty)),
        ("disjoint", (_cube(0, 2), _cube(5, 7)), (apart, empty, small, apart)),
        ("carving-chain", (box_mesh((0, 0, 0), (8, 8, 4)), box_mesh((1, 1, 2), (3, 3, 4)),
                           box_mesh((3, 1, 2), (5, 3, 4)), box_mesh((2, 2, 3), (4, 6, 4))),
         (None, None, _truth(234, 286), None)),
        # Two pillars touch along a whole edge and rejoin at both ends.
        ("pinched-pillars", (box_mesh((0, 0, 0), (4, 4, 6)), box_mesh((0, 0, 2), (2, 2, 4)),
                             box_mesh((2, 2, 2), (4, 4, 4))),
         (None, None, _truth(80, 144, 1, 1, touch), None)),
    )


def _guards():
    cube = _cube(0, 2)
    (a, b, c), *rest = cube.faces
    middle = tuple(Fraction(p + q, 2) for p, q in zip(cube.vertices[a], cube.vertices[b]))
    sliver = Mesh((*cube.vertices, middle), ((a, 8, c), (8, b, c), (a, b, 8), *rest))
    endless, undefined = (Mesh(((float(word), 0, 0), *cube.vertices[1:]), cube.faces)
                          for word in ("inf", "nan"))
    unsplit = weld(cube, box_mesh((2, 2, 0), (4, 4, 2)))
    return (
        (sliver, "ZERO_AREA_FACE"), (endless, "NON_FINITE_COORDINATE"),
        (undefined, "NON_FINITE_COORDINATE"), (unsplit, "NON_MANIFOLD_EDGE"),
        (Mesh(cube.vertices, tuple(rest)), "BOUNDARY_EDGE"))


def build_fixture_catalog() -> FixtureCatalog:
    return FixtureCatalog(tuple(
        Fixture(f"{name}/{operation}", operands, operation, truth)
        for name, operands, truths in _rows() for operation, truth in zip(Operation, truths)
        if truth is not None), _guards())


def micro_carving_chain(step_count: int) -> CarvingChain:
    """All cutters share the block's top plane."""
    if type(step_count) is not int or not 1 <= step_count <= TERRAIN_STEPS:
        raise ValueError(f"step_count must be an integer from 1 to {TERRAIN_STEPS}")
    lows = ((1 + 3 * (s % 15), 1 + 3 * (s // 15), 7 - 5 * s % 6) for s in range(step_count))
    return CarvingChain("IN_REPOSITORY_LATTICE_CHAIN_NOT_UPSTREAM", ((0, 0, 0), (48, 48, 8)),
                        tuple(((x, y, z), (x + 4, y + 4, 8)) for x, y, z in lows))


PinStatus = codes("PinStatus", "OPERANDS_NOT_PINNED", "AWAITING_PIN", "PINNED")


class OperandManifest(NamedTuple):  # operator-supplied
    operation_count: int
    content_sha256: str


class TerrainSpec(NamedTuple):  # published reference targets, never computed results
    operation_count: int
    reference_area: str
    reference_volume: str
    half_width: str
    provenance: str
    status: PinStatus


def terrain_carving_spec(manifest: OperandManifest | None = None,
                         operand_bytes: bytes | None = None) -> TerrainSpec:
    pinned = (manifest is not None and operand_bytes is not None
              and manifest.operation_count == TERRAIN_STEPS
              and sha256(operand_bytes).hexdigest() == manifest.content_sha256.lower())
    return TerrainSpec(TERRAIN_STEPS, "6.1648", "0.5477", "0.00005",
                       "EXTERNAL_REFERENCE_NOT_COMPUTED",
                       PinStatus.PINNED if pinned else PinStatus.OPERANDS_NOT_PINNED)


def terrain_matches(spec: TerrainSpec, area: Fraction | str, volume: Fraction | str) -> bool:
    return all(abs(Fraction(value) - Fraction(target)) <= Fraction(spec.half_width)
               for value, target in zip((area, volume), spec[1:3]))


class ThingiPin(NamedTuple):
    file_identifiers: tuple
    content_sha256: tuple
    triangle_counts: tuple


class ThingiDescriptor(NamedTuple):
    class_id: str
    minimum_triangles: int
    maximum_triangles: int | None  # exclusive
    operation: Operation
    rigid_transform: tuple  # 3 x 4 rows, for the second operand
    pin: ThingiPin | None
    status: PinStatus


def _is_complete(pin, low, high):
    return (pin is not None and all(len(field) == 2 and all(field) for field in pin)
            and all(re.fullmatch("[0-9a-fA-F]{64}", h) for h in pin.content_sha256)
            and min(pin.triangle_counts) > 0
            and low <= sum(pin.triangle_counts) < (high or float("inf")))


def thingi10k_descriptors(pins: dict | None = None) -> tuple:
    """Classes by combined triangle count; `pins` maps class_id to a ThingiPin."""
    shift = ((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1))
    turn = ((0, -1, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0))
    classes = (
        ("pair-100k", 100_000, 250_000, Operation.UNION, shift),
        ("pair-250k", 250_000, 500_000, Operation.INTERSECTION, turn),
        ("pair-500k", 500_000, 1_000_000, Operation.DIFFERENCE, shift),
        ("pair-beyond-1m", 1_000_000, None, Operation.UNION, turn),
    )
    records = []
    for row in classes:
        pin = (pins or {}).get(row[0])
        complete = _is_complete(pin, *row[1:3])
        records.append(ThingiDescriptor(*row, pin if complete else None,
                                        PinStatus.PINNED if complete else PinStatus.AWAITING_PIN))
    return tuple(records)
