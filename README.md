<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# Open Exact CSG

An **Ixapta** open-source library for exact booleans of closed 3D triangle meshes: union, intersection, difference and symmetric
difference. The engine is C++20 behind a small C ABI and needs no GMP, MPFR, CGAL or any other
library. The Python package adds mesh adapters, CAD files, a command line and a Blender add-on.
MIT license.

- **Exact decisions.** Coordinates sit on a 26-bit integer grid. Predicates and the points where
  edges meet planes use fixed-width `__int128` and 512-bit integers, with a floating-point filter in
  front of the 2D orientation test. The build enables AVX2 where the compiler reports it.
- **Clean output.** Cut triangles are retriangulated exactly, by Sloan's constrained edge flips. In
  every test the result is watertight, manifold and free of self-intersections.
- **Deterministic.** The thread count (1 to 16) never changes a byte of the result.
- **Checked independently.** An exact rational oracle and a separate mesh verifier, both in Python,
  judge the native engine.

## Quickstart

You need Python 3.12 or newer, NumPy 2 and a C++20 compiler named `c++`. The first call compiles the
engine and caches it in the temporary directory. To install the package, run this in a checkout:

```sh
pip install .
```

`setup.py` bundles the C++ sources and the Blender add-on in the wheel, as `_native/` and
`_blender_addon/`. The commands below run in a checkout without an install.

### ExactMesh

```python
import open_exact_csg as csg
from open_exact_csg.fixture_catalog import box_mesh

a = csg.ExactMesh.from_mesh(box_mesh((0, 0, 0), (4, 4, 4)))
b = csg.ExactMesh.from_mesh(box_mesh((2, 2, 2), (6, 6, 6)))
print((a + b).volume, (a & b).volume, (a - b).volume)  # 120.0 8.0 56.0
part = a.difference(b, threads=4)
csg.write_cad_mesh(part, "part.stl", csg.CadMeshFormat.STL_BINARY)
```

### trimesh

`boolean_union`, `boolean_intersection` and `boolean_difference` take two or more meshes and return
the type of the first. Open3D-style meshes and `(vertices, faces)` arrays work the same way.

```python
import trimesh
from open_exact_csg import boolean_difference

box = trimesh.creation.box(extents=(2, 2, 2))
ball = trimesh.creation.icosphere(subdivisions=3, radius=1.2)
result = boolean_difference([box, ball], threads=4)  # a trimesh.Trimesh
```

### Blender

The add-on is one file, `blender_addon/ixapta_exact_csg.py`. It needs a Blender whose own Python is
3.12 or newer, and that Python must find this package:

```sh
PYTHONPATH="$PWD/src" blender --python-use-system-env
```

Install the file under Preferences > Add-ons, select two triangulated meshes and choose
Object > Exact Boolean. The tests run its mesh code without Blender, on stand-in objects.

### CAD files on the command line

Formats: `stl_ascii`, `stl_binary`, `obj`, `off`, `ply_ascii`. The command prints a JSON report.

```sh
PYTHONPATH=src python -m open_exact_csg.csg_cli boolean --op difference \
  --mesh-a a.stl --mesh-b b.stl --format stl_binary --output out.off --output-format off
```

### C and C++

```sh
cmake -S native -B build && cmake --build build
```

This builds a shared and a static library. The ABI is `native/include/open_exact_csg_abi.h`.

## Verify and reproduce

Each is one command. Neither uses the network, and the exit code is 0 only if every check passes.

```sh
PYTHONPATH=src python benchmarks/verify_package_regression.py --json-out regression.json
PYTHONPATH=src python benchmarks/repro_vs_cgal_manifold.py --json-out benchmark.json
```

The first is the release gate. It checks 46 coplanar and degenerate fixtures against the oracle, a
pair of displaced icospheres by inclusion and exclusion, 1 against 4 threads bit for bit, and round
trips through every adapter and file format. Volumes must agree to 1e-12. It also audits that the
C++ sources are the v5 engine, and holds the union of a 2,560-triangle pair to a budget of 2000 ms
and 256 MB (`--max-medium-ms`, `--max-medium-rss-mb`). The second prints the fixture and icosphere
measurements with timings as Markdown. `replay_sha256` covers everything except time and memory.

By default no other library is measured, and the reports say so (`offline_reference_only`).
`--mode live_comparators` also runs `manifold3d` and a CGAL driver, given by `--cgal-driver` and
built from `competitors/drivers/cgal_epeck_driver.cpp` (CGAL 6.1 to 6.3). Unless both are present,
it measures nothing and ends with `comparator_unavailable`.

## Performance

The v5 engine is implemented in `native/src/v5/`:

- AVX2 and SSE2 filters in front of the exact predicates, with portable code for other processors
- flat open-addressing hash tables for points, edges and edge pairs
- O(N) edge pairing over a Vertex-CSR, for bounded vertex degree
- planes of the original triangles (`OrigPlane`) computed only when needed, then cached
- a BVH5 built and traversed in parallel, with midpoint partition
- 64-bit binary GCD to reduce homogeneous coordinates

### Recorded: v5 reference benchmark, 51 operations

**Provenance:** these figures were recorded with the v5 reference build, on 8 cores
of an AMD EPYC Milan (Zen 3). The suite is 17 mesh pairs times 3 operations, against compiled CGAL
5.6 (EPECK and EPICK) and manifold3d 4.0.0. They were recorded prior to packaging, and the raw logs
are not included, so the commands above cannot reproduce this table. It is also available as
`RECORDED_BASELINES`.

| Measurement | open-exact-csg v5 | CGAL 5.6 EPECK | CGAL 5.6 EPICK | manifold3d 4.0.0 |
| --- | --- | --- | --- | --- |
| Speedup of open-exact-csg v5, whole suite | - | 5.0x-76x+ (1T 5.0x-22x+, 8T 5.9x-76x+) | 39x-54x (50k and 200k gears) | faster on organic unions, slower on gears |
| 10k organic, 1T | 9.37-15.13 ms | | | slower (union) |
| 50k organic, 8T | 44.68-52.11 ms | | | 85.10 ms (union) |
| 200k organic, 8T | 129.39-139.31 ms | | | slower (union) |
| 50k CAD gears, 8T | 472-518 ms | | | 30-54 ms |
| 200k CAD gears, 8T | 1,583-1,762 ms | > 120,000 ms (timeout) | 84,349-86,845 ms | 83-200 ms |
| Self-intersections, 200k organic | 0 | | | 2 |
| Largest relative volume error vs CGAL | 1.24e-14 | | | 3.35e-08 |
| Peak RSS, 200k organic | 132.9 MB | 349.8 MB | | |
| 1T == 8T, bit for bit | 51 of 51 | | | |
| ASan + UBSan clean | 78 of 78 | | | |

Empty cells were not recorded here. A "+" marks a lower bound, because CGAL EPECK timed out.

## Limits

- **Large coplanar CAD faces are slow.** The recorded gear pairs have about 100k coplanar triangles
  on the planes Z = ±0.25. There the v5 build was 47x-76x faster than CGAL, but still roughly
  10x-15x slower than float32 manifold3d. The cause applies here too: coplanar triangles are
  intersected pair by pair instead of being merged into planar regions first.
- **Results are exact on a grid.** Each operation scales its operands by a power of two and rounds
  them to integers with |coord| <= 2^26. If your coordinates need more bits, expect a relative volume
  error near 1e-8. New vertices are rounded to doubles on output.
- **Inputs must be solid.** Every operand must be a closed triangle mesh, oriented outwards and free
  of self-intersections. Anything else raises an error.
- **You need a compiler.** Wheels bundle the C++ sources, not a compiled library. Until prebuilt wheels
  ship, the first call needs a C++20 compiler.
