import json
import os
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest

import open_exact_csg as csg
from open_exact_csg.fixture_catalog import box_mesh, tetrahedron, weld

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = csg.build_fixture_catalog().fixtures
PAIRS = [f for f in FIXTURES if len(f.operands) == 2]
CHAINS = [f for f in FIXTURES if len(f.operands) > 2]
BOXES = box_mesh((0, 0, 0), (4, 4, 4)), box_mesh((1, 1, 1), (5, 6, 7)), box_mesh((2, 0, 2), (6, 3, 3))
TETRA, CUBE = tetrahedron(6, 6, 6), box_mesh((0, 0, 0), (3, 3, 3))
QUAD = ((0, 1, 3, 2),)
OPTIONAL = {"trimesh", "open3d", "manifold3d", "bpy"}
FOLDS = [csg.boolean_union, csg.boolean_intersection, csg.boolean_difference,
         lambda meshes, **options: csg.boolean_symmetric_difference(*meshes[:2], **options)]


@pytest.fixture(scope="module")
def library():
    return csg.build_native_library()


@pytest.fixture(scope="module")
def addon():
    return SimpleNamespace(**run_path(str(ROOT / "blender_addon" / "ixapta_exact_csg.py")))


class TrimeshLike:
    def __init__(self, vertices, faces, process=True):
        assert process is (type(vertices) is tuple)  # rebuilding must not weld
        self.vertices, self.faces = np.array(vertices), np.array(faces)


class Vectors(list):
    pass


class Open3dLike:
    def __init__(self, vertices=(), triangles=()):
        self.vertices, self.triangles = Vectors(vertices), Vectors(triangles)


class BlenderLike:
    def __init__(self, vertices, faces):
        self.clear_geometry()
        self.from_pydata(vertices, [], faces)

    def clear_geometry(self):
        self.vertices, self.polygons = [], []

    def from_pydata(self, vertices, edges, faces):
        self.vertices += [SimpleNamespace(co=v) for v in vertices]
        self.polygons += [SimpleNamespace(vertices=f) for f in faces]


CONTAINERS = dict(zip(csg.MeshAdapterKind, (
    lambda mesh: tuple(map(np.array, mesh)), csg.ExactMesh.from_mesh, lambda mesh: mesh,
    lambda mesh: TrimeshLike(*mesh), lambda mesh: Open3dLike(*mesh))))


def witness(tmp_path, **facts):
    (tmp_path / "witness.json").write_text(json.dumps(facts, sort_keys=True))


def certify(mesh, truth):
    """Verify any container independently and return its volume."""
    mesh = csg.ExactMesh.from_mesh(mesh)
    report = csg.verify_mesh(mesh.to_rational_mesh())
    assert not report.reasons
    for volume in (report.volume, mesh.volume):
        assert abs(volume - truth) <= 1e-12 * max(1, truth)
    return float(report.volume)


@pytest.mark.parametrize("fixture", PAIRS, ids=lambda f: f.fixture_id)
def test_methods_operators_and_blender_match_the_oracle(fixture, addon, library, tmp_path):
    a, b = map(csg.ExactMesh.from_mesh, fixture.operands)
    index = list(csg.Operation).index(fixture.operation)
    truth = csg.evaluate_boolean(*fixture.operands, fixture.operation).volume
    result = getattr(a, fixture.operation)(b, threads=2, library_path=library)
    operator = (a.__add__, a.__and__, a.__sub__, a.__xor__)[index]
    assert result.sha256_digest() == operator(b).sha256_digest()
    assert result.is_empty == (truth == 0)

    target, cutter = (BlenderLike(*mesh) for mesh in fixture.operands)
    op = list(addon.BlenderBoolOp)[index]
    summary = addon.run_exact_boolean_on_mesh_data(target, cutter, op, library_path=library)
    assert summary == {"operation": op.value, "num_vertices": result.num_vertices,
                       "num_faces": result.num_faces, "contacts_split": result.stats.contacts_split}
    replaced = csg.ExactMesh(*addon.extract_blender_mesh_arrays(target))
    assert replaced.sha256_digest() == result.sha256_digest()
    witness(tmp_path, volume=certify(result, truth), **summary)


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("kind", CONTAINERS)
def test_chains_keep_the_container(kind, index, library, tmp_path):
    fold, op = FOLDS[index], list(csg.Operation)[index]
    operands = BOXES[:2] if index == 3 else BOXES
    truth = csg.evaluate_csg_tree(csg.CsgNode(op, operands)).volume
    meshes = [CONTAINERS[kind](mesh) for mesh in operands]
    result = fold(meshes, library_path=library)
    view = csg.extract_mesh_arrays(result)
    assert (view.kind, view.source_type) == (kind, type(meshes[0]))
    for policy in list(csg.ReturnMeshPolicy)[1:]:
        other = csg.extract_mesh_arrays(fold(meshes, return_policy=policy, library_path=library))
        assert other.kind == policy
        assert (other.vertices == view.vertices).all() and (other.faces == view.faces).all()
    witness(tmp_path, volume=certify(result, truth))


@pytest.mark.parametrize("fixture", CHAINS, ids=lambda f: f.fixture_id)
def test_carving_chains(fixture, library, tmp_path):
    result = csg.boolean_difference(fixture.operands, library_path=library)
    witness(tmp_path, volume=certify(result, fixture.expected.volume))


def test_exact_mesh_is_an_immutable_value():
    vertices, faces = np.array(CUBE.vertices) + 1e6, np.array(CUBE.faces)
    mesh = csg.ExactMesh(vertices, faces)
    vertices[:] = mesh.to_arrays()[0][:] = 0
    assert (mesh.num_vertices, mesh.num_faces, mesh.volume) == (8, 12, 27)
    assert mesh.bounds.tolist() == [[1e6] * 3, [1e6 + 3] * 3]
    assert csg.ExactMesh(mesh.vertices, faces[:, ::-1]).volume == -27
    with pytest.raises(ValueError, match="read-only"):
        mesh.vertices[0] = 1
    empty = csg.ExactMesh.from_mesh(csg.Mesh((), ()))
    assert (empty.is_empty, empty.volume, empty.bounds) == (True, 0, None)


@pytest.mark.parametrize(("mesh", "error"), [
    ((CUBE.vertices, [[0, 1, 8]]), ValueError),
    ((CUBE.vertices, [[0, 1, -1]]), ValueError),
    ((CUBE.vertices, [[0.0, 1.0, 2.0]]), TypeError),
    ((np.array(CUBE.vertices) * np.nan, CUBE.faces), ValueError),
    ((*CUBE, None), ValueError),
    (csg.Mesh(CUBE.vertices, CUBE.faces + QUAD), ValueError),
    *((make(csg.Mesh(CUBE.vertices, QUAD)), ValueError) for make in CONTAINERS.values()
      if make != csg.ExactMesh.from_mesh),
    (None, TypeError),
])
def test_bad_meshes_are_rejected(mesh, error, tmp_path):
    missing = tmp_path / "missing.so"  # so they never reach native code
    for fold in FOLDS:
        with pytest.raises(error):
            fold([CUBE, mesh], library_path=missing)
    for fold in FOLDS[:3]:
        with pytest.raises(ValueError, match="at least 2"):
            fold([CUBE], library_path=missing)


def test_blender_addon_is_headless_and_rejects_quads(addon, tmp_path):
    assert "bpy" not in sys.modules
    assert set(addon.bl_info) == {"name", "author", "version", "blender", "location", "description",
                                  "category"}
    good, quad = BlenderLike(*CUBE), BlenderLike(CUBE.vertices, CUBE.faces + QUAD)
    for pair in ((good, quad), (quad, good)):
        with pytest.raises(ValueError, match="polygon 12 has 4 corners"):
            addon.run_exact_boolean_on_mesh_data(*pair, library_path=tmp_path / "missing.so")
    assert (len(good.polygons), len(quad.polygons)) == (12, 13)


@pytest.mark.parametrize("fmt", csg.CadMeshFormat)
def test_files_round_trip_and_damage_is_rejected(fmt, tmp_path):
    path = tmp_path / "mesh"
    # Binary STL holds binary32 only; the others get coordinates that need every bit.
    scale = {csg.CadMeshFormat.STL_BINARY: 0.375}.get(fmt, 0.1)
    for mesh in (csg.Mesh((), ()), weld(TETRA, box_mesh((-9, -9, -9), (-7, -8, -5)))):
        mesh = csg.ExactMesh.from_mesh(mesh)
        mesh = csg.ExactMesh(mesh.vertices * scale, mesh.faces)
        csg.write_cad_mesh(mesh, path, fmt)
        back = csg.read_cad_mesh(path, fmt)
        assert (back.vertices[back.faces] == mesh.vertices[mesh.faces]).all()
        assert (back.num_vertices, back.num_faces) == (mesh.num_vertices, mesh.num_faces)
    witness(tmp_path, digest=back.sha256_digest(), volume=back.volume)
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    for damaged in (b"", data[:3], data[:83], data[:len(data) // 2], data + b"1 2 3\n",
                    *(b"".join(lines[:-n]) for n in (1, 2, 9))):
        path.write_bytes(damaged)
        with pytest.raises(ValueError):
            csg.read_cad_mesh(path, fmt)


STL = ("solid\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\n"
       "endfacet\nendsolid\n")
OBJ = "o part\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 -1//1\n"
OFF = "OFF # note\n\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
PLY = ("ply\nformat ascii 1.0\ncomment x\nelement vertex 3\nproperty float x\nproperty float y\n"
       "property float z\nproperty uchar red\nelement face 1\n"
       "property list uchar int vertex_index\nend_header\n0 0 0 9\n1 0 0 9\n0 1 0 9\n3 0 1 2\n")


@pytest.mark.parametrize(("fmt", "text", "changes"), [
    ("stl_ascii", STL, {"vertex 1": ["vertex 1 1 0\nvertex 1"], "solid\nf": ["f"], "endsolid": [""]}),
    ("obj", OBJ, {"-1//1": ["3 1", "0", "-4", "4", "x"], "o part": ["curv 1"]}),
    ("off", OFF, {"3 0 1 2": ["4 0 1 2 0", "3 0 1", "3 0 1 3"], "3 1 0": ["3 2 0", "-3 1 0"],
                  "OFF": ["COFF"]}),
    ("ply_ascii", PLY, {"3 0 1 2": ["4 0 1 2 0", "3 0 1 -1"], "ascii": ["binary_little_endian"],
                        "vertex 3": ["vertex 4"], "float z": ["float w"]}),
])
def test_foreign_files_and_their_defects(fmt, text, changes, tmp_path):
    path = tmp_path / "mesh"
    path.write_text(text)
    mesh = csg.read_cad_mesh(path, fmt)
    assert mesh.vertices[mesh.faces].tolist() == [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]]
    for old, defects in {**changes, "1 0 0": ["nan 0 0", "1e999 0 0", "1_0 0 0", "1 0"]}.items():
        assert old in text
        for new in defects:
            path.write_text(text.replace(old, new, 1))
            with pytest.raises(ValueError):
                csg.read_cad_mesh(path, fmt)


def test_binary_stl_never_rounds(tmp_path):
    for scale in (0.1, 1e300):
        mesh = np.array(CUBE.vertices) * scale, CUBE.faces
        with pytest.raises(ValueError, match="exactly"):
            csg.write_cad_mesh(mesh, tmp_path / "mesh", "stl_binary")
    assert not (tmp_path / "mesh").exists()


def cli(folder, fmt, library, **changes):
    csg.write_cad_mesh(TETRA, folder / "a", fmt)
    csg.write_cad_mesh(CUBE, folder / "b", fmt)
    options = {"op": "union", "mesh-a": folder / "a", "mesh-b": folder / "b", "format": fmt,
               "output": folder / "out", "library-path": library} | changes
    return ["boolean", *(f"--{key}={value}" for key, value in options.items())]


@pytest.mark.parametrize("fmt", csg.CadMeshFormat)
@pytest.mark.parametrize("op", csg.Operation)
def test_cli_boolean(op, fmt, library, tmp_path, capsys):
    more = {"op": op, "output-format": "off", "report-json": tmp_path / "report", "threads": 2}
    assert csg.run_csg_cli(cli(tmp_path, fmt, library, **more)) == 0
    facts = json.loads((tmp_path / "report").read_text())
    assert facts == json.loads(capsys.readouterr().out)
    result = csg.read_cad_mesh(tmp_path / "out", "off")
    assert facts["result"]["sha256"] == result.sha256_digest()
    witness(tmp_path, volume=certify(result, csg.evaluate_boolean(TETRA, CUBE, op).volume), **facts)


def test_cli_failures(library, tmp_path, capsys):
    csg.write_cad_mesh((CUBE.vertices, CUBE.faces[1:]), tmp_path / "open", "off")
    for code, changes in (
            (1, {"mesh-b": tmp_path / "open"}), (1, {"mesh-b": tmp_path / "none"}), (1, {"threads": 0}),
            (1, {"format": "obj"}), (1, {"library-path": tmp_path / "a"}), (2, {"op": "xor"})):
        assert csg.run_csg_cli(cli(tmp_path, "off", library, **changes)) == code
        assert "error: " in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_module_entry_point(library, tmp_path):
    def python(*argv):
        return subprocess.run([sys.executable, "-B", *argv], capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": str(ROOT / "src")})

    module = "-m", "open_exact_csg.csg_cli"
    info = python(*module, "info", "--library-path", library)
    assert info.returncode == 0, info.stderr
    facts = json.loads(info.stdout)
    assert (facts["package_version"], facts["abi_version"]) == ("0.1.0", 1)
    assert type(facts["avx2"]) is bool and set(facts["ecosystem"]) == OPTIONAL
    assert python(*module, *cli(tmp_path, "obj", library)).returncode == 0
    witness(tmp_path, digest=csg.read_cad_mesh(tmp_path / "out", "obj").sha256_digest(), **facts)
    assert python(*module, "boolean").returncode == 2
    loaded = python("-c", "import sys, open_exact_csg; print(*sys.modules)").stdout.split()
    assert "numpy" in loaded and OPTIONAL.isdisjoint(loaded)
    assert all(hasattr(csg, name) for name in csg.__all__)
    assert "Copyright (c) 2026 Ixapta" in (ROOT / "LICENSE").read_text().splitlines()
