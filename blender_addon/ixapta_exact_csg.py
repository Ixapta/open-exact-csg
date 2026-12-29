"""Blender add-on: exact boolean of two triangulated, closed meshes.

Blender's Python must be able to import open_exact_csg. Everything except the operator
also works without Blender, on any object with the same mesh interface. Blender itself stores
coordinates as binary32, so there the exact result is rounded once more when it is stored.
"""

from enum import StrEnum
from importlib.util import find_spec

import numpy as np

from open_exact_csg.adapters import ExactMesh
from open_exact_csg.exact_oracle import Mesh, Operation
from open_exact_csg.native_engine import boolean_native

bl_info = {
    "name": "Ixapta Exact Boolean",
    "author": "Ixapta",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Object > Exact Boolean",
    "description": "Exact boolean of the active mesh with the other selected mesh",
    "category": "Mesh",
}


class BlenderBoolOp(StrEnum):
    UNION = "UNION"
    INTERSECT = "INTERSECT"
    DIFFERENCE = "DIFFERENCE"
    SYMMETRIC_DIFFERENCE = "SYMMETRIC_DIFFERENCE"


_OPERATIONS = dict(zip(BlenderBoolOp, Operation, strict=True))  # both in the same order


def extract_blender_mesh_arrays(mesh_data) -> tuple[np.ndarray, np.ndarray]:
    """Raise ValueError unless every polygon is a triangle and every coordinate finite."""
    vertices = [tuple(vertex.co) for vertex in mesh_data.vertices]
    faces = [tuple(polygon.vertices) for polygon in mesh_data.polygons]
    for index, face in enumerate(faces):
        if len(face) != 3:
            raise ValueError(f"polygon {index} has {len(face)} corners; triangulate the mesh first")
    return ExactMesh.from_mesh(Mesh(vertices, faces)).to_arrays()


def run_exact_boolean_on_mesh_data(target_mesh_data, cutter_mesh_data,
                                   op: BlenderBoolOp = BlenderBoolOp.DIFFERENCE, *,
                                   threads: int = 1, library_path=None) -> dict:
    """Replace the target's geometry, unless a mesh is invalid. Both share one coordinate system."""
    op = BlenderBoolOp(op)
    target = extract_blender_mesh_arrays(target_mesh_data)
    cutter = extract_blender_mesh_arrays(cutter_mesh_data)
    result = boolean_native(*target, *cutter, _OPERATIONS[op], threads=threads,
                            library_path=library_path)
    target_mesh_data.clear_geometry()
    target_mesh_data.from_pydata(result.vertices.tolist(), [], result.faces.tolist())
    return {"operation": op.value, "num_vertices": len(result.vertices),
            "num_faces": len(result.faces), "contacts_split": result.stats.contacts_split}


if find_spec("bpy") is not None:
    import bpy

    class MESH_OT_ixapta_exact_csg(bpy.types.Operator):
        """Combine the active mesh with the other selected mesh"""

        bl_idname = "mesh.ixapta_exact_csg"
        bl_label = "Exact Boolean"
        bl_options = {"REGISTER", "UNDO"}

        operation: bpy.props.EnumProperty(
            name="Operation", default=BlenderBoolOp.DIFFERENCE.value,
            items=[(op.value, op.value.replace("_", " ").title(), "") for op in BlenderBoolOp])

        @classmethod
        def poll(cls, context):
            return (context.mode == "OBJECT" and context.active_object in context.selected_objects
                    and [item.type for item in context.selected_objects] == ["MESH", "MESH"])

        def execute(self, context):
            target = context.active_object
            cutter, = (item for item in context.selected_objects if item != target)
            to_target = target.matrix_world.inverted_safe() @ cutter.matrix_world
            moved = cutter.data.copy()
            try:
                moved.transform(to_target)
                if to_target.determinant() < 0:  # a mirror turns the mesh inside out
                    moved.flip_normals()
                run_exact_boolean_on_mesh_data(target.data, moved, self.operation)
            except (OSError, RuntimeError, ValueError) as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            finally:
                bpy.data.meshes.remove(moved)
            return {"FINISHED"}

    def _draw_menu(self, context):
        self.layout.operator(MESH_OT_ixapta_exact_csg.bl_idname)

    def register():
        bpy.utils.register_class(MESH_OT_ixapta_exact_csg)
        bpy.types.VIEW3D_MT_object.append(_draw_menu)

    def unregister():
        bpy.types.VIEW3D_MT_object.remove(_draw_menu)
        bpy.utils.unregister_class(MESH_OT_ixapta_exact_csg)
