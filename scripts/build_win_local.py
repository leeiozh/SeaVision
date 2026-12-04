#!/usr/bin/env python
"""Local offline/online Windows EXE builder for SeaVision.

Mirrors .github/workflows/build-windows.yml on a local Windows machine without
requiring internet access (when ./wheelhouse/ is present).

Strict checks performed before building:
  1. Python 3.8.x x64 (required for Win7/8.1/10/11 compatibility and cp38 wheels).
  2. Exact pinned versions of numpy, scipy, pyinstaller (and matplotlib, netCDF4,
     cftime for debug builds) parsed directly from requirements-win*.txt.
  3. All unit tests from CI run inside the exact build venv.

Usage:
  python scripts/build_win_local.py [prod|debug|all] [--offline] [--skip-tests]
                                    [--allow-any-python] [--recreate-venv]
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV_DIR = os.path.join(ROOT, ".venv-win38")
WHEELHOUSE_DIR = os.path.join(ROOT, "wheelhouse")

EXPECTED_PY_MAJOR_MINOR = (3, 8)
PYINSTALLER_VERSION = "5.13.2"

# Map pip distribution name -> Python import name for version verification
_DIST_TO_IMPORT = {
    "numpy": "numpy",
    "scipy": "scipy",
    "pyinstaller": "PyInstaller",
    "netCDF4": "netCDF4",
    "cftime": "cftime",
    "matplotlib": "matplotlib",
}

UNIT_TESTS = [
    "test/test_config_encoding.py",
    "test/test_idle_no_error.py",
    "test/test_error_heartbeat.py",
    "test/test_no_cmd_spawn.py",
    "test/test_spectral_axes.py",
    "test/test_navi_forward.py",
]


def _parse_requirements(path: str) -> Dict[str, str]:
    """Parse pinned `pkg==ver` entries from a requirements file."""
    pins: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line or "==" not in line:
                continue
            pkg, ver = line.split("==", 1)
            pins[pkg.strip()] = ver.strip()
    return pins


def _venv_python(venv_dir: str) -> str:
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def _run(cmd: List[str], cwd: str = ROOT) -> None:
    print(f">>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd)
    if res.returncode != 0:
        raise SystemExit(f"ERROR: command failed with exit code {res.returncode}: {' '.join(cmd)}")


def _check_host_python(allow_any: bool) -> None:
    bits = struct.calcsize("P") * 8
    ver = sys.version_info
    print(f"Host Python : {sys.executable}")
    print(f"Version     : {ver.major}.{ver.minor}.{ver.micro} ({bits}-bit)")

    if bits != 64:
        raise SystemExit(
            "ERROR: 64-bit Python is required (seavision-win.spec targets x86_64).\n"
            "Install python-3.8.10-amd64.exe (64-bit)."
        )

    if (ver.major, ver.minor) != EXPECTED_PY_MAJOR_MINOR:
        msg = (
            f"Python {ver.major}.{ver.minor} detected, expected "
            f"{EXPECTED_PY_MAJOR_MINOR[0]}.{EXPECTED_PY_MAJOR_MINOR[1]} x64.\n"
            "Only Python 3.8 builds run on Windows 7..11 and match the cp38 wheelhouse."
        )
        if allow_any:
            print(f"WARNING: {msg}")
            print("WARNING: Continuing because --allow-any-python was set (Win7 NOT supported!).")
        else:
            raise SystemExit(
                f"ERROR: {msg}\n"
                "Install python-3.8.10-amd64.exe, or pass --allow-any-python for Win10/11-only."
            )


def _has_wheels(directory: str) -> bool:
    if not os.path.isdir(directory):
        return False
    return any(name.endswith(".whl") for name in os.listdir(directory))


def _ensure_venv(recreate: bool) -> str:
    vpy = _venv_python(VENV_DIR)
    if recreate and os.path.isdir(VENV_DIR):
        print(f"Removing existing venv: {VENV_DIR}")
        shutil.rmtree(VENV_DIR)

    if not os.path.isfile(vpy):
        print(f"Creating build virtualenv: {VENV_DIR}")
        _run([sys.executable, "-m", "venv", VENV_DIR])

    # Verify the existing venv matches host Python version & architecture
    out = subprocess.check_output(
        [vpy, "-c", "import sys, struct; print(sys.version_info[0], sys.version_info[1], struct.calcsize('P')*8)"],
        text=True,
    ).strip().split()
    vmaj, vmin, vbits = int(out[0]), int(out[1]), int(out[2])
    if (vmaj, vmin) != (sys.version_info.major, sys.version_info.minor) or vbits != 64:
        print(f"Existing venv has Python {vmaj}.{vmin} ({vbits}-bit) != host; recreating...")
        shutil.rmtree(VENV_DIR)
        _run([sys.executable, "-m", "venv", VENV_DIR])
    return vpy


def _install_deps(vpy: str, req_file: str, offline_only: bool) -> None:
    has_wh = _has_wheels(WHEELHOUSE_DIR)
    if has_wh:
        print(f"Mode        : OFFLINE (wheelhouse: {WHEELHOUSE_DIR})")
        base_pip = [
            vpy, "-m", "pip", "install",
            "--no-index",
            "--find-links", WHEELHOUSE_DIR,
            "--no-build-isolation",
        ]
    else:
        if offline_only:
            raise SystemExit(
                f"ERROR: --offline requested, but no .whl files found in {WHEELHOUSE_DIR}.\n"
                "Run prepare_offline_kit.bat (while online) to populate wheelhouse/."
            )
        print("Mode        : ONLINE (wheelhouse/ not found; downloading from PyPI)")
        base_pip = [vpy, "-m", "pip", "install"]

    _run(base_pip + ["-r", req_file, f"pyinstaller=={PYINSTALLER_VERSION}"])


def _verify_versions(vpy: str, expected: Dict[str, str]) -> None:
    """Import every pinned library inside the build venv and verify exact version."""
    print("\n=== Verifying installed library versions ===")
    code = (
        "import importlib, json, sys\n"
        "expected = json.loads(sys.argv[1])\n"
        "results = []\n"
        "for dist, (mod_name, want) in expected.items():\n"
        "    try:\n"
        "        m = importlib.import_module(mod_name)\n"
        "        got = getattr(m, '__version__', 'UNKNOWN')\n"
        "    except Exception as e:\n"
        "        got = f'IMPORT_ERROR: {e}'\n"
        "    results.append((dist, want, got))\n"
        "print(json.dumps(results))\n"
    )
    import json
    payload = {
        dist: (_DIST_TO_IMPORT.get(dist, dist), ver)
        for dist, ver in expected.items()
    }
    raw = subprocess.check_output([vpy, "-c", code, json.dumps(payload)], text=True)
    rows: List[Tuple[str, str, str]] = json.loads(raw)

    mismatches = []
    print(f"{'Package':<16} {'Expected':<12} {'Installed':<16} Status")
    print("-" * 56)
    for dist, want, got in rows:
        ok = (got == want)
        status = "OK" if ok else "MISMATCH!"
        print(f"{dist:<16} {want:<12} {got:<16} {status}")
        if not ok:
            mismatches.append((dist, want, got))

    if mismatches:
        raise SystemExit(
            "\nERROR: Library version mismatch detected — aborting build to prevent "
            "incompatible EXE.\n"
            "Try running with --recreate-venv or refreshing wheelhouse/."
        )
    print("All library versions match exactly.\n")


def _build_target(vpy: str, spec: str, distpath: str, workpath: str) -> None:
    print(f"=== Building {spec} -> {distpath}/seavision/ ===")
    _run([
        vpy, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        spec,
        "--distpath", distpath,
        "--workpath", workpath,
    ])
    cfg_src = os.path.join(ROOT, "config.ini")
    cfg_dst = os.path.join(ROOT, distpath, "seavision", "config.ini")
    if os.path.isfile(cfg_src) and not os.path.isfile(cfg_dst):
        shutil.copy2(cfg_src, cfg_dst)
        print(f"Copied default config.ini -> {cfg_dst}")


def _run_tests(vpy: str) -> None:
    print("\n=== Running unit tests in build Python ===")
    for test_rel in UNIT_TESTS:
        test_abs = os.path.join(ROOT, test_rel)
        if os.path.isfile(test_abs):
            _run([vpy, test_rel])
    print("All unit tests passed.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Windows EXE builder for SeaVision")
    parser.add_argument(
        "target",
        nargs="?",
        default="prod",
        choices=("prod", "debug", "all"),
        help="What to build: prod (default, no matplotlib), debug (with matplotlib), or all",
    )
    parser.add_argument("--offline", action="store_true", help="Fail if wheelhouse/ is missing")
    parser.add_argument("--skip-tests", action="store_true", help="Skip unit tests")
    parser.add_argument("--allow-any-python", action="store_true", help="Allow Python != 3.8 (Win10/11 only)")
    parser.add_argument("--recreate-venv", action="store_true", help="Delete and rebuild .venv-win38")
    args = parser.parse_args()

    print("=== SeaVision Local Windows Builder ===")
    _check_host_python(allow_any=args.allow_any_python)

    req_file = (
        os.path.join(ROOT, "requirements-win-debug.txt")
        if args.target in ("debug", "all")
        else os.path.join(ROOT, "requirements-win.txt")
    )
    expected = _parse_requirements(req_file)
    expected["pyinstaller"] = PYINSTALLER_VERSION

    vpy = _ensure_venv(recreate=args.recreate_venv)
    _install_deps(vpy, req_file, offline_only=args.offline)
    _verify_versions(vpy, expected)

    if args.target in ("prod", "all"):
        _build_target(vpy, "seavision-win.spec", "dist", "build")
    if args.target in ("debug", "all"):
        _build_target(vpy, "seavision-win-debug.spec", "dist-debug", "build-debug")

    if not args.skip_tests:
        _run_tests(vpy)

    print("=== BUILD COMPLETE ===")
    if args.target in ("prod", "all"):
        print(f"  PROD  : {os.path.join(ROOT, 'dist', 'seavision', 'seavision.exe')}")
    if args.target in ("debug", "all"):
        print(f"  DEBUG : {os.path.join(ROOT, 'dist-debug', 'seavision', 'seavision.exe')}")


if __name__ == "__main__":
    main()
