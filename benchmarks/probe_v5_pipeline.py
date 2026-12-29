"""Check that the v5 pipeline header is complete and compiles without warnings."""

from __future__ import annotations

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.probe_v5_intersect import native_simd_flags

HEADER = "native/src/v5/oecsg_v5_pipeline.hpp"
HEADERS = (*(f"native/src/v5/oecsg_v5_{part}.hpp"
             for part in ("exact", "tables", "bvh", "tri_stitch", "intersect")), HEADER)
SYMBOLS = (
    "#include <chrono>", '#include "oecsg_v5_intersect.hpp"', "enum TriClass : uint8_t ",
    "struct SubMesh ", "SloanScratch scratch;", "FlatU64Set barrier_edges;",
    "void classify_coplanar_range(", "orient2d_orig_hom(", "struct HalfAdj ",
    "std::vector<HalfAdj> csr(", "struct UnionFind5 ", "classify_centroid_in_solid_v5(",
    "void build_and_classify_v5(", "std::vector<CompactKept> kept;",
    "stitch_and_split_contacts_v5(", "TriMesh boolean_v5(",
)


def probe_v5_pipeline_header(repo_root: Path | None = None) -> dict[str, object]:
    """Report what is wrong with the header. "ok" is true if nothing is."""
    root = Path(__file__).resolve().parents[1] if repo_root is None else Path(repo_root)
    for name in HEADERS:
        if not (root / name).is_file():
            raise FileNotFoundError(f"missing native header: {name}")
    compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError("a C++20 compiler is required, but there is no c++ on the path")

    text = (root / HEADER).read_text(encoding="utf-8")
    missing = [symbol for symbol in SYMBOLS if symbol not in text]
    maps = sum((root / name).read_text(encoding="utf-8").count("std::map") for name in HEADERS)
    variants = {"portable": ["-U__SSE2__", "-U__AVX2__"]}
    if simd := native_simd_flags(compiler):
        variants["avx2"] = simd

    def check(flags: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [compiler, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", *flags,
             "-I", str(root / "native"), "-x", "c++", "-"],
            input='#include "src/v5/oecsg_v5_pipeline.hpp"\n', capture_output=True, text=True)

    with ThreadPoolExecutor(len(variants)) as pool:
        results = dict(zip(variants, pool.map(check, variants.values())))
    errors = {name: done.stderr for name, done in results.items() if done.returncode}
    return {
        "ok": not missing and not maps and not errors,
        "headers": list(HEADERS),
        "missing_symbols": missing,
        "std_map_count": maps,
        "checked": list(variants),
        "compile_errors": errors,
    }
