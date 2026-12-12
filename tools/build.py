"""Build the installable extension ZIP from src/cad_workbench + vendor/runtime.

Usage:  vendor/runtime/python.exe tools/build.py [--label NAME]
Output: dist/CAD-Workbench-<version>[-<label>]-windows-x64.zip
"""
import argparse
import ast
from pathlib import Path
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src" / "cad_workbench"
RUNTIME = ROOT / "vendor" / "runtime"
DIST = ROOT / "dist"


def build(label=None):
    manifest = tomllib.loads((SOURCE / "blender_manifest.toml").read_text(encoding="utf-8"))
    assert manifest["platforms"] == ["windows-x64"], manifest["platforms"]
    assert (RUNTIME / "python.exe").is_file(), f"Missing bundled runtime in {RUNTIME}"
    suffix = f"-{label}" if label else ""
    DIST.mkdir(exist_ok=True)
    archive = DIST / f"CAD-Workbench-{manifest['version']}{suffix}-windows-x64.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as zipped:
        for file in sorted(SOURCE.iterdir()):
            if file.is_file() and file.suffix in {".py", ".toml", ".md"}:
                if file.suffix == ".py":
                    ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
                zipped.write(file, file.name)
        for file in sorted(RUNTIME.rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                zipped.write(file, (Path("runtime") / file.relative_to(RUNTIME)).as_posix())
    with ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        print(f"{archive}: {len(zipped.namelist())} files, {archive.stat().st_size:,} bytes")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", help="optional build label, e.g. offset-fix")
    build(parser.parse_args().label)
