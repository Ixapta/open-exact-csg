"""Acceptance tests, all on the main thread."""

import json
import sys
import threading
from hashlib import sha256
from pathlib import Path

import pytest

import open_exact_csg.exact_oracle as exact_oracle
import open_exact_csg.fixture_catalog as fixture_catalog
import open_exact_csg.mesh_verifier as mesh_verifier
import open_exact_csg.bench_contract as bench_contract

CATALOG = fixture_catalog.build_fixture_catalog()
FAMILIES = tuple(bench_contract.Family)
CUBE = fixture_catalog.box_mesh((0, 0, 0), (2, 2, 2))
OFF = bench_contract.export_mesh(CUBE)


def _with_faces(*faces):
    return exact_oracle.Mesh(CUBE.vertices, faces)


def _moved(count, offset):
    return CUBE._replace(vertices=tuple(
        (x + offset * (i < count), y, z) for i, (x, y, z) in enumerate(CUBE.vertices)))


MUTANTS = (
    (_with_faces(CUBE.faces[0][::-1], *CUBE.faces[1:]), "INCONSISTENT_ORIENTATION"),
    (_with_faces(CUBE.faces[0], *CUBE.faces), "DUPLICATE_FACE"),
    (_with_faces(*(f[::-1] for f in CUBE.faces)), "NON_POSITIVE_VOLUME"),
    (_moved(1, 3), "SELF_INTERSECTION"),
    *CATALOG.guards,
)


@pytest.mark.parametrize("fixture", CATALOG.fixtures, ids=lambda f: f.fixture_id)
def test_declared_truth_is_reproduced(fixture):
    result, truth = exact_oracle.evaluate_csg_tree(fixture.tree), fixture.expected
    report = mesh_verifier.verify_mesh(result.mesh, truth)
    assert (result.volume, result.area) == (truth.volume, truth.area)
    assert report.reasons == () and not any(report[1:8])
    assert report.contact_count == result.contact_count
    assert report.euler_characteristic == 2 * (truth.components - truth.genus)


def test_boolean_volume_identities():
    for a, b in {f.operands for f in CATALOG.fixtures if len(f.operands) == 2}:
        union, both, minus, either = (
            exact_oracle.evaluate_boolean(a, b, op).volume for op in exact_oracle.Operation)
        volume_a, volume_b = (mesh_verifier.verify_mesh(m).volume for m in (a, b))
        assert union + both == volume_a + volume_b
        assert minus + both == volume_a and either == union - both


@pytest.mark.parametrize(("mesh", "reason"), MUTANTS)
def test_planted_mutants_are_rejected(mesh, reason):
    assert reason in mesh_verifier.verify_mesh(mesh).reasons
    with pytest.raises(mesh_verifier.MeshInputError):
        exact_oracle.evaluate_boolean(mesh, CUBE, "union")


def test_hausdorff_zero_is_exact():
    pairs = zip(CUBE.faces[::2], CUBE.faces[1::2])
    other = _with_faces(*(t for (a, b, c), (_, _, d) in pairs for t in ((b, c, d), (b, d, a))))
    assert set(other.faces) != set(CUBE.faces) and mesh_verifier.hausdorff_zero(CUBE, other)
    for wrong in (_moved(8, 1), _with_faces(*CUBE.faces[1:]), MUTANTS[1][0]):
        assert not mesh_verifier.hausdorff_zero(CUBE, wrong)


def test_carving_chains_agree_between_oracles():
    for steps in range(1, 7):
        chain = fixture_catalog.micro_carving_chain(steps)
        cells = exact_oracle.evaluate_lattice_carving(chain)
        solid = exact_oracle.evaluate_csg_tree(chain.tree)
        assert (solid.volume, solid.area) == cells
        assert mesh_verifier.verify_mesh(solid.mesh).reasons == ()
    chain = fixture_catalog.micro_carving_chain(223)
    assert len(chain.cutters) == 223 and "NOT_UPSTREAM" in chain.label
    assert 0 < exact_oracle.evaluate_lattice_carving(chain).volume < 48 * 48 * 8


def test_benchmarks_stay_unpinned():
    spec, data = fixture_catalog.terrain_carving_spec(), b"operands"
    assert spec[:3] == (223, "6.1648", "0.5477") and "NOT_COMPUTED" in spec.provenance
    manifest = fixture_catalog.OperandManifest(223, sha256(data).hexdigest())
    assert fixture_catalog.terrain_carving_spec(manifest, data).status == "PINNED"
    for unpinned in (spec, fixture_catalog.terrain_carving_spec(manifest, b"other")):
        assert unpinned.status == "OPERANDS_NOT_PINNED"
    cases = (("6.16485", "0.54765"), ("6.164851", "0.5477"), ("6.1648", "0.547649"))
    assert [fixture_catalog.terrain_matches(spec, *c) for c in cases] == [True, False, False]
    classes = fixture_catalog.thingi10k_descriptors()
    assert {c.status for c in classes} == {"AWAITING_PIN"} and {c.pin for c in classes} == {None}
    assert (classes[0][1], classes[-1][1:3]) == (100_000, (1_000_000, None))


def test_competitors_are_never_substituted(tmp_path):
    empty = bench_contract.probe_competitors({})
    assert len(FAMILIES) == 4 and [(r.family, r.availability, r.reason) for r in empty] == [
        (family, "UNAVAILABLE", "NOT_CONFIGURED") for family in FAMILIES]
    stub, python = tmp_path / "test stub", Path(sys.executable).resolve()
    stub.write_bytes(b"#!/bin/sh\n# IXAPTA_TEST_STUB\necho Blender 4.2.0\n")
    stub.chmod(0o755)
    pin = sha256(python.read_bytes()).hexdigest()
    for entry in ((stub, None), (python, pin), (tmp_path / "absent", None)):
        search = dict.fromkeys(FAMILIES, bench_contract.SearchEntry(*entry))
        records = bench_contract.probe_competitors(search)
        assert {r.availability for r in records} == {"UNAVAILABLE"}
    with pytest.raises(ValueError, match="unavailable"):
        bench_contract.run_competitor(empty[0], "union", CUBE, CUBE, 1.0)


def test_argv_reaches_the_process_unchanged(tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text("# IXAPTA_TEST_STUB\nimport json, os, sys\n"
                    "print(json.dumps([sys.argv[1:], dict(os.environ)]))\n")
    paths = tuple(str(tmp_path / name) for name in ("a b;.off", "$(id) 'q'.off", "`c` | d&.off"))
    for family in FAMILIES:
        argv = bench_contract.build_competitor_argv(family, "/opt/x y/tool", "union", *paths)
        assert type(argv) is tuple and {type(a) for a in argv} == {str}
        assert argv[0] == "/opt/x y/tool" and argv[-3:] == paths
        run = bench_contract.execute_argv((sys.executable, "-B", str(stub), *argv[1:]), 10.0)
        received, env = json.loads(run.stdout)
        assert tuple(received) == argv[1:]
        assert (env["CUDA_VISIBLE_DEVICES"], env["OMP_NUM_THREADS"]) == ("", "2")
    with pytest.raises(ValueError):
        bench_contract.build_competitor_argv(FAMILIES[0], "tool", "symmetric_difference", *paths)


@pytest.mark.parametrize(("data", "reason"), (
    (OFF[:-1], "TRUNCATED"), (OFF[:OFF.rindex(b"3 ")], "TRUNCATED"),
    (OFF + b"0\n", "TRAILING_DATA"), (OFF.replace(b"8 12", b"8 x"), "BAD_COUNT"),
    (OFF.replace(b"8 12", b"8 99999999"), "OVERSIZED"),
    (OFF.replace(b"3 0 1 3", b"3 0 1 8"), "INDEX_OUT_OF_RANGE"),
    (OFF.replace(b"0 0 2", b"0 0 nan"), "NON_FINITE"),
    (OFF.replace(b"0 0 2", b"0 0 1/0"), "BAD_NUMBER"),
))
def test_parser_fails_closed(data, reason):
    with pytest.raises(mesh_verifier.MeshInputError) as caught:
        bench_contract.parse_competitor_mesh(data)
    assert caught.value.reason == reason


def _witness():
    solids = {}
    for fixture in CATALOG.fixtures:
        result = exact_oracle.evaluate_csg_tree(fixture.tree)
        data = bench_contract.export_mesh(result.mesh)
        assert bench_contract.parse_competitor_mesh(data) == (*result.mesh, "EXACT_OUTPUT")
        solids[fixture.fixture_id] = [sha256(data).hexdigest(), str(result.volume),
                                      [[r, str(c)] for r, c in result.area], result.contact_count]
    witness = {"solids": solids, "competitors": bench_contract.probe_competitors({}),
               "terrain": fixture_catalog.terrain_carving_spec(),
               "pairs": fixture_catalog.thingi10k_descriptors()}
    return json.dumps(witness, sort_keys=True, indent=1).encode("ascii")


def test_exports_and_witness_are_byte_identical(tmp_path):
    assert threading.current_thread() is threading.main_thread()
    for layout in ("binary32.off", "binary64.obj"):
        data = bench_contract.export_mesh(CUBE, layout)
        assert bench_contract.parse_competitor_mesh(data, layout) == (*CUBE, "ROUNDED_OUTPUT")
    path = tmp_path / "witness.json"
    path.write_bytes(_witness())
    assert path.read_bytes() == _witness()
