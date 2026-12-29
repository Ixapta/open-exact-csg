"""Exact CSG ground truth, independent verification and competitor benchmark contract."""

import importlib

import open_exact_csg.exact_oracle as exact_oracle
import open_exact_csg.fixture_catalog as fixture_catalog
import open_exact_csg.mesh_verifier as mesh_verifier
import open_exact_csg.bench_contract as bench_contract
from open_exact_csg.exact_oracle import (
    CsgNode, Mesh, Operation, evaluate_boolean, evaluate_csg_tree, evaluate_lattice_carving)
from open_exact_csg.fixture_catalog import (
    build_fixture_catalog, micro_carving_chain, terrain_carving_spec, thingi10k_descriptors)
from open_exact_csg.mesh_verifier import Expectation, hausdorff_zero, verify_mesh
from open_exact_csg.bench_contract import (
    build_competitor_argv, export_mesh, parse_competitor_mesh, probe_competitors)
import open_exact_csg.native_engine as native_engine
from open_exact_csg.native_engine import (
    BuildSystem, NativeBooleanResult, NativeEngineConfig, NativeStats, NativeStatus,
    boolean_native, build_native_library, evaluate_boolean_native)
from open_exact_csg import adapters, mesh_io
from open_exact_csg.adapters import (
    ExactMesh, MeshAdapterKind, MeshArrayView, ReturnMeshPolicy, boolean_difference,
    boolean_intersection, boolean_symmetric_difference, boolean_union, extract_mesh_arrays)
from open_exact_csg.mesh_io import CadMeshFormat, read_cad_mesh, write_cad_mesh
import open_exact_csg.release_verify as release_verify
from open_exact_csg.release_verify import (
    RECORDED_BASELINES, ComparatorProvenance, RegressionMode, RegressionReport,
    RegressionStatus, ReproMode, ReproReport, render_repro_markdown, run_repro_benchmark,
    verify_package_regression)

__version__ = "0.1.0"

__all__ = [
    "RECORDED_BASELINES", "ComparatorProvenance", "RegressionMode", "RegressionReport",
    "RegressionStatus", "ReproMode", "ReproReport", "release_verify", "render_repro_markdown",
    "run_repro_benchmark", "verify_package_regression",
    "CadMeshFormat", "ExactMesh", "MeshAdapterKind", "MeshArrayView", "ReturnMeshPolicy",
    "adapters", "boolean_difference", "boolean_intersection", "boolean_symmetric_difference",
    "boolean_union", "csg_cli", "extract_mesh_arrays", "mesh_io", "read_cad_mesh", "run_csg_cli",
    "write_cad_mesh",
    "BuildSystem", "NativeBooleanResult", "NativeEngineConfig", "NativeStats", "NativeStatus",
    "boolean_native", "build_native_library", "evaluate_boolean_native", "native_engine",
    "CsgNode", "Expectation", "Mesh", "Operation", "__version__", "build_competitor_argv",
    "build_fixture_catalog", "evaluate_boolean", "evaluate_csg_tree", "evaluate_lattice_carving",
    "exact_oracle", "export_mesh", "fixture_catalog", "hausdorff_zero", "mesh_verifier",
    "micro_carving_chain", "parse_competitor_mesh", "probe_competitors", "bench_contract",
    "terrain_carving_spec", "thingi10k_descriptors", "verify_mesh",
]


def __getattr__(name: str):
    """Import the command line on first use: python -m warns if the package already has."""
    if name not in ("csg_cli", "run_csg_cli"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module("open_exact_csg.csg_cli")
    return module if name == "csg_cli" else module.run_csg_cli
