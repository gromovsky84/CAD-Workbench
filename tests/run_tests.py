"""Run all CAD Workbench tests: engine tests, then the Blender smoke test per Blender version.

Usage (from the project root):
  vendor/runtime/python.exe tests/run_tests.py                 # build ZIP, test on Blender 5.3
  vendor/runtime/python.exe tests/run_tests.py --all           # every Blender found (5.2/5.3/5.4)
  vendor/runtime/python.exe tests/run_tests.py --zip path.zip  # test an existing ZIP, skip build
  vendor/runtime/python.exe tests/run_tests.py --gui           # also drive tools in a real Blender window

Each Blender run uses a fresh temporary profile (BLENDER_USER_RESOURCES), so the user's
real Blender preferences and installed extensions are never touched.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
BLENDER_ROOT = Path(os.environ.get("CAD_BLENDER_ROOT", r"D:\Programs"))
sys.path.insert(0, str(ROOT / "tools"))


def blenders(versions):
    found = {}
    for exe in sorted(BLENDER_ROOT.glob("blender */blender.exe")):
        version = exe.parent.name.split(" ", 1)[1]
        if not versions or version in versions:
            found[version] = exe
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--versions", nargs="*", default=["5.3"],
                        help="Blender versions to test (default 5.3, the author's working version); --all for every install")
    parser.add_argument("--all", action="store_true", help="test every Blender found under CAD_BLENDER_ROOT")
    parser.add_argument("--skip-engine", action="store_true")
    parser.add_argument("--gui", action="store_true",
                        help="also run interactive tests (tests/gui_*.py) in a real Blender window")
    parser.add_argument("--only", nargs="+", metavar="GUI_TEST",
                        help="run only these GUI tests (e.g. gui_spiral) and skip the engine and smoke runs; "
                             "the quick check after a change")
    parser.add_argument("--skip-smoke", action="store_true", help="skip the background blender_smoke.py run")
    args = parser.parse_args()
    if args.only:
        args.gui = args.skip_engine = args.skip_smoke = True

    failed = False
    if not args.skip_engine:
        print("== engine tests")
        failed |= subprocess.run([sys.executable, str(ROOT / "tests" / "test_engine.py")]).returncode != 0

    archive = args.zip
    if archive is None:
        import build
        archive = build.build("test")

    out_root = ROOT / "tests" / "out"
    for version, exe in ({} if args.skip_smoke else blenders([] if args.all else args.versions)).items():
        print(f"== Blender {version}: {exe}")
        out = out_root / version
        with TemporaryDirectory(prefix=f"cad-profile-{version}-") as profile:
            env = {**os.environ, "BLENDER_USER_RESOURCES": profile}
            proc = subprocess.run(
                [str(exe), "-b", "--factory-startup", "--python", str(ROOT / "tests" / "blender_smoke.py"),
                 "--", str(archive), str(out)],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=900,
            )
        (out_root).mkdir(exist_ok=True)
        (out_root / f"blender-{version}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        report = out / "results.txt"
        if not report.is_file():
            print(f"  NO RESULTS (exit {proc.returncode}); see tests/out/blender-{version}.log")
            failed = True
            continue
        text = report.read_text(encoding="utf-8")
        print("  " + text.replace("\n", "\n  "))
        failed |= "FAIL |" in text
    if args.gui:
        for version, exe in blenders([] if args.all else args.versions).items():
            for script in sorted((ROOT / "tests").glob("gui_*.py")):
                if args.only and script.stem not in {name.removesuffix(".py") for name in args.only}:
                    continue
                print(f"== GUI {script.stem} on Blender {version} (a Blender window opens briefly)")
                out = out_root / f"{script.stem}-{version}"
                with TemporaryDirectory(prefix=f"cad-gui-{version}-") as profile:
                    proc = subprocess.run(
                        [str(exe), "--factory-startup", "--enable-event-simulate", "--python", str(script),
                         "--", str(archive), str(out)],
                        env={**os.environ, "BLENDER_USER_RESOURCES": profile},
                        capture_output=True, encoding="utf-8", errors="replace", timeout=900,
                    )
                (out_root / f"{script.stem}-{version}.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
                report = out / "results.txt"
                text = report.read_text(encoding="utf-8") if report.is_file() else "FAIL | no results"
                print("  " + text.replace("\n", "\n  "))
                failed |= "FAIL |" in text
    print("\nRESULT:", "FAILED" if failed else "ALL PASSED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
