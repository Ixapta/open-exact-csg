"""Check that the v5 intersection header is complete and compiles without warnings."""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

HEADER = "native/src/v5/oecsg_v5_intersect.hpp"
SYMBOLS = (
    "#include <immintrin.h>", "__m256d", "_mm256_cmp_pd", "_mm256_movemask_pd",
    "void weld_and_validate_operand_v5(", "void find_and_intern_intersections_v5(",
    "void propagate_active_edges_par_v5(", "struct LazyPlanes5 ", "std::vector<OrigPlane> planes;",
    "FlatPointTable known;", "struct OecsgStatusError ", "struct PairEvent5 ",
    "struct IntersectState5 ",
)


def native_simd_flags(compiler: str) -> list[str]:
    """The flags that turn on the AVX2 code, or none if this machine cannot run it."""
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        return []
    macros = subprocess.run([compiler, "-march=native", "-dM", "-E", "-x", "c++", "-"],
                            input="", capture_output=True, text=True, check=True).stdout
    return ["-march=native"] if "#define __AVX2__ " in macros else []


def probe_v5_intersect_header(repo_root: Path | None = None) -> dict[str, object]:
    """Report what is wrong with the header. "ok" is true if nothing is."""
    root = Path(__file__).resolve().parents[1] if repo_root is None else Path(repo_root)
    header = root / HEADER
    if not header.is_file():
        raise FileNotFoundError(f"missing native header: {HEADER}")
    compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError("a C++20 compiler is required, but there is no c++ on the path")

    text = header.read_text(encoding="utf-8")
    missing = [symbol for symbol in SYMBOLS if symbol not in text]
    maps = text.count("std::map")
    simd = native_simd_flags(compiler)
    variants = {"portable": ["-U__SSE2__", "-U__AVX2__"]}
    if simd:
        variants["avx2"] = simd
    errors = {}
    for name, flags in variants.items():
        done = subprocess.run(
            [compiler, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", *flags,
             "-I", str(root / "native"), "-x", "c++", "-"],
            input='#include "src/v5/oecsg_v5_intersect.hpp"\n', capture_output=True, text=True)
        if done.returncode:
            errors[name] = done.stderr
    return {
        "ok": not missing and not maps and not errors,
        "missing_symbols": missing,
        "std_map_count": maps,
        "checked": list(variants),
        "compile_errors": errors,
    }
