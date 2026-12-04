#!/usr/bin/env python
"""Download all Windows x64 Python 3.8 wheels into ./wheelhouse/ for offline builds.

Run this ONCE while you have internet access.
Requires Python 3.8 (64-bit) so pip evaluates PEP 508 environment markers
(e.g. cftime, pyinstaller's importlib-metadata, matplotlib's importlib-resources)
for Python 3.8 rather than a newer host Python.

If Python 3.8 is not installed yet, running with --with-python-installer
downloads python-3.8.10-amd64.exe into ./wheelhouse/ first and tells you to
install it and re-run.

Usage:
  python scripts/prepare_offline_kit.py [--prod-only] [--with-python-installer]
"""
import argparse
import os
import struct
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WHEELHOUSE_DIR = os.path.join(ROOT, "wheelhouse")
PYINSTALLER_VERSION = "5.13.2"

PYTHON_38_INSTALLER_NAME = "python-3.8.10-amd64.exe"
PYTHON_38_INSTALLER_URL = f"https://www.python.org/ftp/python/3.8.10/{PYTHON_38_INSTALLER_NAME}"


def _run(cmd):
    print(f">>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit(f"ERROR: command failed with exit code {res.returncode}")


def _download_python_installer() -> str:
    dst = os.path.join(WHEELHOUSE_DIR, PYTHON_38_INSTALLER_NAME)
    if not os.path.isfile(dst):
        print(f"Downloading {PYTHON_38_INSTALLER_URL} -> {dst}", flush=True)
        urllib.request.urlretrieve(PYTHON_38_INSTALLER_URL, dst)
        print(f"Saved: {dst}")
    else:
        print(f"Installer already exists: {dst}")
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare offline Windows cp38 wheelhouse")
    parser.add_argument(
        "--prod-only",
        action="store_true",
        help="Download only prod wheels (requirements-win.txt); default includes debug wheels too",
    )
    parser.add_argument(
        "--with-python-installer",
        action="store_true",
        help=f"Also download {PYTHON_38_INSTALLER_NAME} into wheelhouse/",
    )
    args = parser.parse_args()

    os.makedirs(WHEELHOUSE_DIR, exist_ok=True)

    # Always fetch the Python 3.8.10 x64 installer FIRST so the user immediately
    # has it if Python 3.8 is not installed on this machine yet.
    installer_path = None
    if args.with_python_installer:
        installer_path = _download_python_installer()

    bits = struct.calcsize("P") * 8
    ver = sys.version_info
    print(f"Running Python: {ver.major}.{ver.minor}.{ver.micro} ({bits}-bit) [{sys.executable}]")

    if (ver.major, ver.minor) != (3, 8) or (sys.platform == "win32" and bits != 64):
        print()
        print("ERROR: Python 3.8 (64-bit) is required to download the cp38 wheelhouse.")
        print("Why  : pip evaluates PEP 508 environment markers (cftime, pyinstaller,")
        print("       matplotlib) using the running Python version, so Python 3.12+")
        print("       fails on cftime/numpy markers and skips Python 3.8-only wheels")
        print("       (importlib-metadata, importlib-resources).")
        print()
        if installer_path:
            print("Next steps:")
            print(f"  1. Run the downloaded installer: {installer_path}")
            print("     (You can keep your existing Python; py -3.8-64 will select 3.8)")
            print("  2. Re-run: prepare_offline_kit.bat")
        else:
            print("Install python-3.8.10-amd64.exe and re-run.")
        raise SystemExit(2)

    req_file = os.path.join(
        ROOT, "requirements-win.txt" if args.prod_only else "requirements-win-debug.txt"
    )

    cmd = [
        sys.executable, "-m", "pip", "download",
        "-r", req_file,
        f"pyinstaller=={PYINSTALLER_VERSION}",
        "setuptools",
        "wheel",
        "-d", WHEELHOUSE_DIR,
    ]

    # Cross-downloading from Linux Python 3.8 -> Windows x64 wheels
    if sys.platform != "win32":
        cmd += [
            "--platform", "win_amd64",
            "--python-version", "3.8",
            "--implementation", "cp",
            "--abi", "cp38",
            "--only-binary=:all:",
        ]

    _run(cmd)

    whls = sorted(f for f in os.listdir(WHEELHOUSE_DIR) if f.endswith(".whl"))
    total_mb = sum(
        os.path.getsize(os.path.join(WHEELHOUSE_DIR, f))
        for f in os.listdir(WHEELHOUSE_DIR)
        if os.path.isfile(os.path.join(WHEELHOUSE_DIR, f))
    ) / (1024 * 1024)
    print(f"\n=== Offline kit ready: {len(whls)} wheels ({total_mb:.1f} MB) in {WHEELHOUSE_DIR} ===")
    print("On the offline Windows PC:")
    print(f"  1. Install {PYTHON_38_INSTALLER_NAME} (check 'Add Python 3.8 to PATH')")
    print("  2. Run: build_local.bat --offline")


if __name__ == "__main__":
    main()
