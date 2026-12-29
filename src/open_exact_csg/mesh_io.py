"""Lossless triangle mesh files. The caller names the format; it is never guessed.

Text formats hold every double exactly. Binary STL holds binary32, so writing any other coordinate
raises ValueError instead of rounding it. STL normals are written as zero: the corner order gives
them. STL stores no indices: its reader welds equal corners, also those of touching sheets that the
boolean engine keeps apart.
"""

import re
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from open_exact_csg.adapters import ExactMesh


class CadMeshFormat(StrEnum):
    STL_ASCII = "stl_ascii"
    STL_BINARY = "stl_binary"
    OBJ = "obj"
    OFF = "off"
    PLY_ASCII = "ply_ascii"


_STL_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
_STL_FACET = [(b"facet", 5), (b"outer", 2), *[(b"vertex", 4)] * 3, (b"endloop", 1),
              (b"endfacet", 1)]  # first word and word count of each line
# OBJ declares no sizes, so our writer adds them; that makes a truncated file detectable.
_OBJ_SIZES = re.compile(rb"# open-exact-csg (\d+) (\d+)")
_OBJ_INDEX = re.compile(rb"(-?\d{1,18})(/-?\d*){0,2}")
_OBJ_IGNORED = {b"vn", b"vt", b"o", b"g", b"s", b"usemtl", b"mtllib"}
_PLY_HEADER = re.compile(
    rb"ply\nformat ascii 1\.0\nelement vertex (\d+)\n"
    rb"property \w+ x\nproperty \w+ y\nproperty \w+ z\n((?:property \w+ \w+\n)*)"
    rb"element face (\d+)\nproperty list \w+ \w+ vertex_ind(?:ices|ex)")


def _need(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _floats(words):
    _need(not any(b"_" in word for word in words), "malformed number")  # Python would accept it
    return tuple(map(float, words))


def _ints(words):
    _need(all(re.fullmatch(rb"\d{1,18}", word) for word in words), "malformed count or index")
    return tuple(map(int, words))


def _rows(data: bytes) -> list:
    """The words of every line that has any."""
    return [words for words in map(bytes.split, data.splitlines()) if words]


def _indexed(vertices, faces) -> ExactMesh:
    """ExactMesh rejects non-finite coordinates and indices out of range."""
    return ExactMesh(np.array(vertices, float).reshape(-1, 3), np.array(faces, int).reshape(-1, 3))


def _welded(corners) -> ExactMesh:
    index = {}
    ids = [index.setdefault(tuple(corner), len(index)) for corner in corners]
    return _indexed(list(index), ids)


def _table(rows, num_vertices, num_faces, columns) -> ExactMesh:
    """Vertex rows, then rows of an arity and that many indices, as in OFF and PLY."""
    _need(len(rows) == num_vertices + num_faces, "the size does not match the header")
    points, faces = rows[:num_vertices], [_ints(row) for row in rows[num_vertices:]]
    _need(all(len(row) == columns for row in points), f"every vertex must have {columns} values")
    _need(all(face[0] == 3 and len(face) == 4 for face in faces), "every face must be a triangle")
    return _indexed([_floats(row[:3]) for row in points], [face[1:] for face in faces])


def _read_stl_ascii(data):
    rows = _rows(data.lower())
    _need([row[0] for row in rows[:1] + rows[1:][-1:]] == [b"solid", b"endsolid"],
          "STL must run from 'solid' to 'endsolid'")
    body = rows[1:-1]
    _need([(row[0], len(row)) for row in body] == _STL_FACET * (len(body) // len(_STL_FACET)),
          "malformed STL facet; each has exactly 3 vertices")
    return _welded(_floats(row[1:]) for row in body if row[0] == b"vertex")


def _read_stl_binary(data):
    count = int.from_bytes(data[80:84], "little")
    _need(len(data) == 84 + count * _STL_RECORD.itemsize, "STL size does not match its count")
    corners = np.frombuffer(data, _STL_RECORD, offset=84)["corners"]
    return _welded(corners.reshape(-1, 3).tolist())


def _obj_index(word, count):
    """1-based, or relative to the latest vertex; texture and normal indices are dropped."""
    match = _OBJ_INDEX.fullmatch(word)
    index = int(match[1]) if match else 0
    _need(index != 0, "malformed OBJ index")
    return index - 1 if index > 0 else count + index


def _read_obj(data):
    vertices, faces = [], []
    for key, *words in _rows(re.sub(rb"#.*", b"", data)):
        if key in _OBJ_IGNORED:
            continue
        _need(key in (b"v", b"f") and len(words) == 3, f"not a point or triangle: {key} {words}")
        if key == b"v":
            vertices.append(_floats(words))
        else:
            faces.append([_obj_index(word, len(vertices)) for word in words])
    sizes = _OBJ_SIZES.match(data)
    _need(_ints(sizes.groups()) == (len(vertices), len(faces)) if sizes else faces, "truncated OBJ")
    return _indexed(vertices, faces)


def _read_off(data):
    rows = _rows(re.sub(rb"#.*", b"", data))
    _need(rows[:1] == [[b"OFF"]] and [len(row) for row in rows[1:2]] == [3],
          "OFF must start with 'OFF' and 3 counts")
    num_vertices, num_faces, _ = _ints(rows[1])
    return _table(rows[2:], num_vertices, num_faces, 3)


def _read_ply_ascii(data):
    rows = _rows(data)
    _need([b"end_header"] in rows, "truncated PLY header")
    end = rows.index([b"end_header"])
    header = _PLY_HEADER.fullmatch(b"\n".join(
        b" ".join(row) for row in rows[:end] if row[0] not in (b"comment", b"obj_info")))
    _need(header, "expected ASCII PLY 1.0 with x, y, z, then faces of only indices")
    return _table(rows[end + 1:], *_ints(header.group(1, 3)), 3 + header[2].count(b"\n"))


def _lines(prefix, array):
    return [prefix + " ".join(map(repr, row)) for row in array.tolist()]


def _text(rows) -> bytes:
    return "".join(f"{row}\n" for row in rows).encode("ascii")


def _write_stl_ascii(mesh):
    rows = ["solid mesh"]
    for corners in mesh.vertices[mesh.faces]:
        rows += ["facet normal 0 0 0", "outer loop", *_lines("vertex ", corners), "endloop",
                 "endfacet"]
    return _text([*rows, "endsolid mesh"])


def _write_stl_binary(mesh):
    records, corners = np.zeros(mesh.num_faces, _STL_RECORD), mesh.vertices[mesh.faces]
    with np.errstate(over="ignore"):  # infinity fails the comparison
        records["corners"] = corners
    _need((records["corners"] == corners).all(), "binary STL cannot store this exactly")
    return b"binary STL".ljust(80) + mesh.num_faces.to_bytes(4, "little") + records.tobytes()


def _write_obj(mesh):
    return _text([f"# open-exact-csg {mesh.num_vertices} {mesh.num_faces}",
                  *_lines("v ", mesh.vertices), *_lines("f ", mesh.faces.astype(int) + 1)])


def _write_off(mesh):
    return _text(["OFF", f"{mesh.num_vertices} {mesh.num_faces} 0",
                  *_lines("", mesh.vertices), *_lines("3 ", mesh.faces)])


def _write_ply_ascii(mesh):
    return _text(["ply", "format ascii 1.0", f"element vertex {mesh.num_vertices}",
                  *(f"property double {axis}" for axis in "xyz"),
                  f"element face {mesh.num_faces}", "property list uchar int vertex_indices",
                  "end_header", *_lines("", mesh.vertices), *_lines("3 ", mesh.faces)])


_CODECS = dict(zip(CadMeshFormat, (
    (_read_stl_ascii, _write_stl_ascii), (_read_stl_binary, _write_stl_binary),
    (_read_obj, _write_obj), (_read_off, _write_off), (_read_ply_ascii, _write_ply_ascii))))


def read_cad_mesh(path: Path | str, fmt: CadMeshFormat | str) -> ExactMesh:
    """Raise ValueError for anything but a complete, finite triangle mesh."""
    read, _ = _CODECS[CadMeshFormat(fmt)]
    return read(Path(path).read_bytes())


def write_cad_mesh(mesh: Any, path: Path | str, fmt: CadMeshFormat | str) -> None:
    """Write any mesh that ExactMesh.from_mesh takes; nothing is written if it is invalid."""
    _, write = _CODECS[CadMeshFormat(fmt)]
    Path(path).write_bytes(write(ExactMesh.from_mesh(mesh)))
