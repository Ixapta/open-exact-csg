"""Exact mesh verifier: recomputes everything from the mesh and never imports the oracle.

Predicates run on integers, scaled by the common denominator.
"""

from collections import Counter, defaultdict
from enum import StrEnum
from fractions import Fraction
from functools import cache
from math import gcd, isfinite, isqrt, lcm
from typing import NamedTuple


def codes(name, *members):
    return StrEnum(name, {member: member for member in members})


# In the order of the checks in verify_mesh; the last three are input faults.
Reason = codes(
    "Reason", "BOUNDARY_EDGE", "NON_MANIFOLD_EDGE", "NON_MANIFOLD_VERTEX",
    "INCONSISTENT_ORIENTATION", "ZERO_AREA_FACE", "DUPLICATE_FACE", "SELF_INTERSECTION",
    "NON_POSITIVE_VOLUME", "COMPONENT_MISMATCH", "EULER_MISMATCH", "VOLUME_MISMATCH",
    "AREA_MISMATCH", "CONTACT_MISMATCH",
    "BAD_COORDINATE_TYPE", "NON_FINITE_COORDINATE", "BAD_INDEX")
ContactFlag = codes("ContactFlag", "ABSENT", "PRESENT")


class MeshInputError(ValueError):
    def __init__(self, reason: StrEnum) -> None:
        super().__init__(reason)
        self.reason = reason


class Expectation(NamedTuple):  # independently declared truth; None is not checked
    volume: Fraction | None = None
    area: tuple | None = None
    components: int | None = None
    genus: int | None = None
    contact: ContactFlag | None = None


class MeshReport(NamedTuple):
    reasons: tuple  # empty exactly when the mesh is accepted
    boundary_edges: int
    non_manifold_edges: int
    non_manifold_vertices: int
    inconsistent_orientations: int
    zero_area_faces: int
    duplicate_faces: int
    self_intersections: int
    contact_count: int
    shells: int
    euler_characteristic: int
    volume: Fraction
    area: tuple
    area_enclosure: tuple


def _sub(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _input_fault(mesh):
    for vertex in mesh.vertices:
        if len(vertex) != 3 or any(type(c) not in (int, float, Fraction) for c in vertex):
            return "BAD_COORDINATE_TYPE"
        if any(type(c) is float and not isfinite(c) for c in vertex):
            return "NON_FINITE_COORDINATE"
    size = len(mesh.vertices)
    good = all(len(f) == 3 and all(type(i) is int and 0 <= i < size for i in f) for f in mesh.faces)
    return None if good else "BAD_INDEX"


def _denominator(mesh):
    return lcm(*(Fraction(c).denominator for v in mesh.vertices for c in v))


class _Triangle(NamedTuple):
    face: tuple
    corners: tuple
    normal: tuple
    offset: int
    box: tuple
    fences: tuple  # inward half-space of each edge


def _triangles(mesh, scale):
    points = [tuple(int(Fraction(c) * scale) for c in v) for v in mesh.vertices]
    for face in mesh.faces:
        a, b, c = corners = tuple(points[i] for i in face)
        normal = cross(_sub(b, a), _sub(c, a))
        inward = ((cross(normal, _sub(q, p)), p) for p, q in ((a, b), (b, c), (c, a)))
        yield _Triangle(tuple(face), corners, normal, dot(normal, a),
                        tuple((min(x), max(x)) for x in zip(*corners)),
                        tuple((n, dot(n, p)) for n, p in inward))


def _clip(points, normal, offset):
    result, levels = [], [dot(normal, p) - offset for p in points]
    for i, here in enumerate(levels):
        before = levels[i - 1]
        if before * here < 0:
            t = Fraction(before, before - here)
            result.append(tuple(a + (b - a) * t for a, b in zip(points[i - 1], points[i])))
        if here >= 0:
            result.append(points[i])
    return result


def _common(s, t):
    """Extreme common points; three or more span an area."""
    points = s.corners
    if any(dot(t.normal, p) != t.offset for p in points):
        points = _clip(_clip(points, t.normal, t.offset), tuple(-n for n in t.normal), -t.offset)
    for fence in t.fences:
        points = _clip(points, *fence)
    points = sorted(set(points))
    flat = all(_collinear(points[0], points[-1], p) for p in points)
    return [points[0], points[-1]] if flat and len(points) > 2 else points


def _collinear(a, b, p):
    return not any(cross(_sub(b, a), _sub(p, a)))


def _candidates(first, second):
    """Index pairs of triangles whose boxes meet, by a sweep along x."""
    live = {}, {}
    for _, closing, side, i, box in sorted(
            (t.box[0][end], end, side, i, t.box) for side, group in enumerate((first, second))
            for i, t in enumerate(group) for end in (0, 1)):
        if closing:
            del live[side][i]
            continue
        _, y, z = live[side][i] = box
        for j, (_, v, w) in live[1 - side].items():
            if y[0] <= v[1] and v[0] <= y[1] and z[0] <= w[1] and w[0] <= z[1]:
                yield (j, i) if side else (i, j)


def _arms(t, start, stop, owners):
    """Directions in which the surface leaves a segment: two if manifold."""
    for k, (normal, offset) in enumerate(t.fences):
        if dot(normal, start) == offset == dot(normal, stop):
            edge = frozenset((t.face[k], t.face[(k + 1) % 3]))
            return [_sub(next(c for v, c in zip(o.face, o.corners) if v not in edge), start)
                    for o in owners[edge]]
    across = cross(t.normal, _sub(stop, start))
    return [across, tuple(-c for c in across)]


def swept(axis, a, u, b) -> bool:
    """Is u strictly inside the counter-clockwise sweep a -> b?"""
    return sum(dot(axis, cross(p, q)) > 0 for p, q in ((a, u), (u, b), (b, a))) > 1


def _crosses(s, t, segment, owners):
    axis = _sub(segment[1], segment[0])
    first, second = (_arms(o, *segment, owners) for o in (s, t))
    if {len(first), len(second)} != {2}:
        return False  # the edge counters report it
    (a, b), (c, d) = first, second
    return any(swept(axis, a, p, b) and swept(axis, b, q, a) for p, q in ((c, d), (d, c)))


def _intersections(triangles, owners):
    """Count improper pairs and contacts: segments, plus points on no segment."""
    improper, segments, points = 0, set(), set()
    solid = [t for t in triangles if any(t.normal)]
    for s, t in ((solid[i], solid[j]) for i, j in _candidates(solid, solid) if i < j):
        shared = sorted(c for v, c in zip(s.face, s.corners) if v in t.face)
        found = _common(s, t)
        if not found or (found == shared and len(found) < 3):
            continue  # disjoint or legal adjacency
        if len(found) > 2 or (len(found) == 2 and _crosses(s, t, found, owners)):
            improper += 1
        elif len(found) == 2:
            segments.add(tuple(found))
        else:
            points.add(found[0])
    loose = [p for p in points if not any(
        _collinear(a, b, p) and dot(_sub(p, a), _sub(p, b)) <= 0 for a, b in segments)]
    return improper, len(segments) + len(loose)


def group_roots(links) -> dict:
    """Union-find: map every item to the representative of its group."""
    parent = {item: item for link in links for item in link}

    def find(x):
        while parent[x] != x:
            parent[x] = x = parent[parent[x]]
        return x

    for a, b in links:
        parent[find(a)] = find(b)
    return {x: find(x) for x in parent}


def _group_count(links):
    return len(set(group_roots(links).values()))


@cache
def split_square(n: int) -> tuple[int, int]:
    """n = root**2 * rest; finds prime factors up to 4096 and a square cofactor."""
    root, p = 1, 2
    while p <= 4096 and p * p <= n:
        while n % (p * p) == 0:
            n, root = n // (p * p), root * p
        p += 1
    whole = isqrt(n)
    return (root * whole, 1) if whole * whole == n else (root, n)


def _collect(terms):
    """Merge radicands whose product is a square; roots of other radicands are independent."""
    merged = {}
    for radicand, coefficient in sorted(terms):
        for known in merged:
            whole = isqrt(known * radicand)
            if whole * whole == known * radicand:
                merged[known] += coefficient * Fraction(whole, known)
                break
        else:
            merged[radicand] = Fraction(coefficient)
    return tuple((r, c) for r, c in merged.items() if c)


def enclose_area(terms: tuple) -> tuple[str, str]:
    """Outward-rounded decimals around a sum of positive coefficient * sqrt(radicand)."""
    unit, low, high = 10**12, 0, 0
    for radicand, c in terms:
        square = c.numerator**2 * radicand * unit**2
        below = isqrt(square) // c.denominator
        low, high = low + below, high + below + ((below * c.denominator) ** 2 != square)
    return tuple(f"{v // unit}.{v % unit:012d}" for v in (low, high))


def _exact_area(triangles, scale):
    totals = Counter()
    for normal in filter(any, (t.normal for t in triangles)):
        content = gcd(*normal)
        root, rest = split_square(sum((n // content) ** 2 for n in normal))
        totals[rest] += root * content
    return _collect((rest, Fraction(total, 2 * scale**2)) for rest, total in totals.items())


def verify_mesh(mesh, expected: Expectation = Expectation()) -> MeshReport:
    fault = _input_fault(mesh)
    if fault:
        return MeshReport((Reason(fault),), *[0] * 11, (), ("0", "0"))
    scale = _denominator(mesh)
    triangles = list(_triangles(mesh, scale))
    owners, directed, fans = defaultdict(list), Counter(), defaultdict(list)
    for t in triangles:
        a, b, c = t.face
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            owners[frozenset((p, q))].append(t)
            directed[p, q] += 1
            fans[p].append((q, r))
    sizes = [len(around) for around in owners.values()]
    improper, contacts = _intersections(triangles, owners)
    defects = (
        sizes.count(1), sum(s > 2 for s in sizes),
        sum(_group_count(links) > 1 for links in fans.values()),
        sum(len(around) == len(edge) == 2 and directed[tuple(edge)] != 1
            for edge, around in owners.items()),
        sum(not any(t.normal) for t in triangles),
        len(triangles) - len({frozenset(t.face) for t in triangles}), improper)
    shells = _group_count(directed)
    euler = len(fans) - len(owners) + len(triangles)
    volume = Fraction(sum(dot(t.corners[0], t.normal) for t in triangles), 6 * scale**3)
    area = _exact_area(triangles, scale)
    components = shells if expected.components is None else expected.components
    contact = ContactFlag.PRESENT if contacts else ContactFlag.ABSENT
    failures = (
        *defects, triangles and volume <= 0, shells != components,
        expected.genus is not None and euler != 2 * (components - expected.genus),
        expected.volume not in (None, volume),
        expected.area is not None and _collect([*area, *((r, -c) for r, c in expected.area)]),
        expected.contact not in (None, contact))
    return MeshReport(tuple(code for code, failed in zip(Reason, failures) if failed), *defects,
                      contacts, shells, euler, volume, area, enclose_area(area))


def _loop_area(points, normal):
    """Twice the area times the length of the plane normal."""
    return sum(dot(normal, cross(p, q)) for p, q in zip(points, (*points[1:], *points[:1])))


def _overlap(first, second, normal):
    total = 0
    for i, j in _candidates(first, second):
        points = first[i].corners
        for fence in second[j].fences:
            points = _clip(points, *fence)
        total += _loop_area(points, normal)
    return total


def hausdorff_zero(mesh_a, mesh_b) -> bool:
    """Per oriented plane, the areas of A, B and the overlaps AB, AA and BB must be equal."""
    fault = _input_fault(mesh_a) or _input_fault(mesh_b)
    if fault:
        raise MeshInputError(Reason(fault))
    scale = lcm(_denominator(mesh_a), _denominator(mesh_b))
    planes = defaultdict(lambda: ([], []))
    for side, mesh in enumerate((mesh_a, mesh_b)):
        for t in _triangles(mesh, scale):
            if not any(t.normal):
                raise MeshInputError(Reason.ZERO_AREA_FACE)
            content = gcd(*t.normal)
            plane = tuple(n // content for n in t.normal), Fraction(t.offset, content)
            planes[plane][side].append(t)
    for (normal, _), (a, b) in planes.items():
        areas = {sum(_loop_area(t.corners, normal) for t in group) for group in (a, b)}
        areas |= {_overlap(p, q, normal) for p, q in ((a, b), (a, a), (b, b))}
        if len(areas) != 1:
            return False
    return True
