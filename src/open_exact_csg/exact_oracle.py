"""Exact boolean oracle over Python integers and fractions.

Points are reduced homogeneous integers (x, y, z, w), w > 0; planes have primitive outward normals.
A new vertex is a meet of three original planes or an edge midpoint, so nothing is ever rounded.
"""

from collections import Counter, defaultdict
from enum import StrEnum
from fractions import Fraction
from itertools import count, product
from math import gcd, lcm
from typing import NamedTuple

from open_exact_csg.mesh_verifier import (
    MeshInputError, cross, dot, group_roots, split_square, swept, verify_mesh)

Operation = StrEnum("Operation", "UNION INTERSECTION DIFFERENCE SYMMETRIC_DIFFERENCE")  # lower case


class Mesh(NamedTuple):
    vertices: tuple
    faces: tuple  # triangles, counter-clockwise seen from outside


class CsgNode(NamedTuple):
    operation: Operation
    children: tuple  # meshes or nodes; difference removes every later child from the first


class SolidResult(NamedTuple):
    mesh: Mesh
    volume: Fraction
    area: tuple  # sorted (square-free radicand, coefficient) terms
    contact_count: int


class LatticeResult(NamedTuple):
    volume: Fraction
    area: tuple


# A fragment's class is the solid's occupancy just (below, above) it: inside (1, 1), outside (0, 0),
# coplanar-same (1, 0), coplanar-opposite (0, 1). It is kept when the operation maps its two sides
# differently, which is the regularized-boolean table.
_COMBINE = {
    Operation.UNION: any,
    Operation.INTERSECTION: all,
    Operation.DIFFERENCE: lambda bits: bits[0] and not any(bits[1:]),
    Operation.SYMMETRIC_DIFFERENCE: lambda bits: sum(bits) % 2 == 1,
}


class _Facet(NamedTuple):
    plane: tuple
    edges: tuple  # edges[i] joins corners[i] and corners[i + 1], positive inside
    corners: tuple
    box: tuple


def _at(plane, p):
    return dot(plane, p) + plane[3] * p[3]


def _toward(a, b):  # a positive multiple of b - a
    return tuple(b[i] * a[3] - a[i] * b[3] for i in range(3))


def _primitive(values):
    divisor = gcd(*values) or 1
    return tuple(v // divisor for v in values)


def _point(x, y, z, w):
    return _primitive((x, y, z, w) if w > 0 else (-x, -y, -z, -w))


def _plane_through(normal, p):
    return _primitive((*(n * p[3] for n in normal), -dot(normal, p)))


def _meet(p, q, r):
    qr, rp, pq = cross(q, r), cross(r, p), cross(p, q)
    return _point(*(-(p[3] * qr[i] + q[3] * rp[i] + r[3] * pq[i]) for i in range(3)), dot(p, qr))


def _affine(p):
    return tuple(Fraction(c, p[3]) for c in p[:3])


def _facet(plane, edges, corners):
    axes = tuple(zip(*map(_affine, corners)))
    return _Facet(plane, edges, corners, tuple((min(a), max(a)) for a in axes))


def _boxes_meet(f, g):
    return all(a[0] <= b[1] and b[0] <= a[1] for a, b in zip(f.box, g.box))


def _load_solid(mesh):
    report = verify_mesh(mesh)
    if report.reasons:
        raise MeshInputError(report.reasons[0])
    points, facets = [], []
    for vertex in mesh.vertices:
        weight = lcm(*(Fraction(c).denominator for c in vertex))
        points.append(_point(*(int(Fraction(c) * weight) for c in vertex), weight))
    for face in mesh.faces:
        a, b, c = corners = tuple(points[i] for i in face)
        normal = cross(_toward(a, b), _toward(a, c))
        edges = tuple(_plane_through(cross(normal, _toward(p, q)), p)
                      for p, q in ((a, b), (b, c), (c, a)))
        facets.append(_facet(_plane_through(normal, a), edges, corners))
    return facets


def _split(facet, plane):
    signs = [_at(plane, p) for p in facet.corners]
    if min(signs) >= 0 or max(signs) <= 0:
        return [facet]
    pieces = []
    for side in (1, -1):
        cut, corners, edges = tuple(side * v for v in plane), [], []
        for i, corner in enumerate(facet.corners):
            here, there = side * signs[i], side * signs[(i + 1) % len(signs)]
            if here >= 0:
                corners.append(corner)
                edges.append(cut if here == 0 and there < 0 else facet.edges[i])
            if here * there < 0:
                corners.append(_meet(facet.plane, facet.edges[i], plane))
                edges.append(cut if here > 0 else facet.edges[i])
        pieces.append(_facet(facet.plane, tuple(edges), tuple(corners)))
    return pieces


def _split_by(facet, others):
    pieces, flipped = [facet], tuple(-v for v in facet.plane)
    for other in (o for o in others if _boxes_meet(facet, o)):
        for cut in other.edges if other.plane in (facet.plane, flipped) else (other.plane,):
            pieces = [q for p in pieces for q in (_split(p, cut) if _boxes_meet(p, other) else [p])]
    return pieces


def _interior(corners):
    weight = lcm(*(p[3] for p in corners))
    return _point(*(sum(p[i] * (weight // p[3]) for p in corners) for i in range(3)),
                  weight * len(corners))


def _classify(point, plane, solid):
    """Exact ray parity; only finitely many of the rays (1, k, k*k) are degenerate."""
    for f in solid:
        if _at(f.plane, point) == 0 and all(_at(e, point) >= 0 for e in f.edges):
            return (True, False) if dot(f.plane, plane) > 0 else (False, True)
    for k in count(2):
        ray, crossings = (1, k, k * k), 0
        for f in solid:
            height, slope = _at(f.plane, point), dot(f.plane, ray)
            if height == slope == 0:
                break
            if height * slope >= 0:
                continue
            sign = 1 if slope > 0 else -1
            hit = (*(sign * (point[i] * slope - height * ray[i]) for i in range(3)),
                   sign * slope * point[3])
            nearest = min(_at(e, hit) for e in f.edges)
            if nearest == 0:
                break
            crossings += nearest > 0
        else:
            return (crossings % 2 == 1,) * 2


def _flatten(tree, leaves):
    if not isinstance(tree, CsgNode):
        leaves.append(_load_solid(tree))
        return len(leaves) - 1
    if tree.operation not in _COMBINE or not tree.children:
        raise ValueError("a node needs a known operation and at least one child")
    return CsgNode(tree.operation, tuple(_flatten(child, leaves) for child in tree.children))


def _occupied(node, bits):
    if isinstance(node, int):
        return bits[node]
    return _COMBINE[node.operation]([_occupied(c, bits) for c in node.children])


def _select(node, leaves):
    kept = []
    for index, solid in enumerate(leaves):
        others = [f for other in leaves if other is not solid for f in other]
        for piece in (p for facet in solid for p in _split_by(facet, others)):
            point = _interior(piece.corners)
            sides = [(True, False) if other is solid else _classify(point, piece.plane, other)
                     for other in leaves]
            if any(below != above for below, above in sides[:index]):
                continue  # an earlier operand owns it
            below, above = (_occupied(node, bits) for bits in zip(*sides))
            if below != above:
                kept.append(piece.corners if below else piece.corners[::-1])
    return kept


def _conform(polygons, middles):
    """Insert the vertices that lie on edges, so neighbours share whole edges."""
    lines, sides, loops = defaultdict(set), [], [[] for _ in polygons]
    for loop, corners in zip(loops, polygons):
        for p, q in zip(corners, (*corners[1:], corners[0])):
            way = _primitive(_toward(p, q))
            axis = max(way, tuple(-c for c in way))
            points = lines[axis, _affine((*cross(p, axis), p[3]))]
            points.update((p, q, *middles.get(frozenset((p, q)), ())))
            sides.append((loop, way, p, q, points))
    for loop, way, p, q, points in sides:
        places = {v: Fraction(dot(way, v), v[3]) for v in points}
        loop += sorted((v for v in points if places[p] <= places[v] < places[q]), key=places.get)
    return loops


def _bends(a, b, c):
    return any(cross(_toward(a, b), _toward(b, c)))


def _triangulate(loop):
    """Clip strict corners, never leaving a collinear rest."""
    triangles = []
    while len(loop) > 3:
        for i, corner in enumerate(loop):
            ear, rest = (loop[i - 1], corner, loop[(i + 1) % len(loop)]), loop[:i] + loop[i + 1:]
            if _bends(*ear) and any(_bends(rest[0], rest[1], p) for p in rest[2:]):
                break
        else:
            raise ArithmeticError("fragment loop is not weakly convex")
        triangles.append(ear)
        loop = rest
    return [*triangles, tuple(loop)]


def _wedge_pairs(edge, uses):
    """A solid wedge runs counter-clockwise from a backward face to the next forward one."""
    axis = _toward(*edge)
    arms = [(face, _toward(edge[0], apex), forward) for face, apex, forward in uses]
    pairs = [(f, g) for f, a, leaving in arms for g, b, entering in arms
             if entering and not leaving and not any(swept(axis, a, u, b) for _, u, _ in arms)]
    if 2 * len(pairs) != len(uses):
        raise ArithmeticError("selected fragments do not close")
    return pairs


def _sheets(triangles):
    """Split contacts into 2-manifold sheets.

    The sheets at a pinned edge rejoin at both ends, so it first needs a vertex in between.
    """
    uses, links = defaultdict(list), []
    for f, tri in enumerate(triangles):
        for i, p in enumerate(tri):
            q = tri[(i + 1) % 3]
            uses[min(p, q), max(p, q)].append((f, tri[i - 1], p < q))
    for edge, around in uses.items():
        links += [((f, p), (g, p)) for f, g in _wedge_pairs(edge, around) for p in edge]
    root = group_roots(links)
    corners = [[root[f, p] for p in tri] for f, tri in enumerate(triangles)]
    numbers = {r: n for n, r in enumerate(dict.fromkeys(r for tri in corners for r in tri))}
    copies = Counter(p for _, p in numbers)
    crowded = [edge for edge, around in uses.items() if len(around) > 2]
    pinned = [e for e in crowded
              if 2 * len({tuple(root[u[0], p] for p in e) for u in uses[e]}) < len(uses[e])]
    touching = {p for p, n in copies.items() if n > 1}.difference(*crowded)
    mesh = Mesh(tuple(_affine(p) for _, p in numbers),
                tuple(tuple(numbers[r] for r in tri) for tri in corners))
    return mesh, len(crowded) + len(touching), pinned


def _area(triangles):
    terms = defaultdict(Fraction)
    for a, b, c in triangles:
        doubled = cross(_toward(a, b), _toward(a, c))
        content = gcd(*doubled)
        root, rest = split_square(sum((v // content) ** 2 for v in doubled))
        terms[rest] += Fraction(content * root, 2 * a[3] * a[3] * b[3] * c[3])
    return tuple(sorted(terms.items()))


def evaluate_csg_tree(tree: CsgNode | Mesh) -> SolidResult:
    """Evaluate the whole tree at once on the original planes of its leaves."""
    leaves, middles, pinned = [], {}, True
    polygons = _select(_flatten(tree, leaves), leaves)
    while pinned:
        polygons = _conform(polygons, middles)
        triangles = [t for loop in polygons for t in _triangulate(loop)]
        mesh, contacts, pinned = _sheets(triangles)
        middles = {frozenset(edge): (_interior(edge),) for edge in pinned}
    volume = sum(Fraction(dot(a, cross(b, c)), 6 * a[3] * b[3] * c[3]) for a, b, c in triangles)
    return SolidResult(mesh, Fraction(volume), _area(triangles), contacts)


def evaluate_boolean(mesh_a: Mesh, mesh_b: Mesh, op: Operation | str) -> SolidResult:
    return evaluate_csg_tree(CsgNode(op, (mesh_a, mesh_b)))


def evaluate_lattice_carving(chain) -> LatticeResult:
    """Separate oracle: count the unit cells and exposed cell faces left."""
    if not all(type(a) is type(b) is int and a < b
               for box in (chain.block, *chain.cutters) for a, b in zip(*box)):
        raise ValueError("a box needs ordered integer corners")
    base, top = chain.block
    cells = set(product(*map(range, base, top)))
    for low, high in chain.cutters:
        cells.difference_update(product(*map(range, low, high)))
    exposed = sum((*c[:i], c[i] + s, *c[i + 1:]) not in cells
                  for c in cells for i in range(3) for s in (1, -1))
    return LatticeResult(Fraction(len(cells)), ((1, Fraction(exposed)),) if exposed else ())
