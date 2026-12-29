"""Puts the C++ sources and the Blender add-on into wheels. The metadata is in pyproject.toml.

The package compiles its engine on first use, so an install without a checkout needs the sources.
Only running this file needs setuptools, importing it does not.
"""

import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PACKAGE = "open_exact_csg"
NATIVE_SUFFIXES = frozenset((".h", ".hpp", ".cpp", ".inc"))


def collect_native_files(repo_root: Path) -> tuple[Path, ...]:
    """The C++ sources and CMakeLists.txt, in order."""
    return tuple(path for path in sorted((Path(repo_root) / "native").rglob("*"))
                 if path.is_file()
                 and (path.suffix in NATIVE_SUFFIXES or path.name == "CMakeLists.txt"))


def collect_blender_addon_files(repo_root: Path) -> tuple[Path, ...]:
    return tuple(sorted((Path(repo_root) / "blender_addon").rglob("*.py")))


def _plan_copies(repo_root: Path, pkg_build_dir: Path) -> list[tuple[Path, Path]]:
    """Each file to bundle, and where it goes."""
    root, target = Path(repo_root), Path(pkg_build_dir)
    return [(path, target / folder / path.relative_to(root / source))
            for source, folder, files in (
                ("native", "_native", collect_native_files(root)),
                ("blender_addon", "_blender_addon", collect_blender_addon_files(root)))
            for path in files]


def copy_asset_trees(repo_root: Path, pkg_build_dir: Path) -> list[str]:
    """Copy both trees into the built package. Returns the paths of the copies."""
    copies = _plan_copies(repo_root, pkg_build_dir)
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)  # an earlier copy of a read-only file cannot be overwritten
        shutil.copy2(source, target)
    return [str(target) for _, target in copies]


def make_build_py_class(base_cmd: type) -> type:
    """Extend the build_py command. Editable installs use the checkout, so they get no copies."""

    class BuildPyWithAssets(base_cmd):
        def run(self):
            super().run()
            if not getattr(self, "editable_mode", False):
                copy_asset_trees(REPO_ROOT, Path(self.build_lib) / PACKAGE)

        def get_outputs(self, include_bytecode=1):
            outputs = list(super().get_outputs(include_bytecode))
            if not getattr(self, "editable_mode", False):
                copies = _plan_copies(REPO_ROOT, Path(self.build_lib) / PACKAGE)
                outputs += [str(target) for _, target in copies]
            return outputs

    return BuildPyWithAssets


if __name__ == "__main__":
    from setuptools import setup
    from setuptools.command.build_py import build_py

    setup(cmdclass={"build_py": make_build_py_class(build_py)})
