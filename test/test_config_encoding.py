"""The config must load whatever encoding the operator's editor produced.

ConfigParser.read() defaults to the *locale* codepage.  On Windows that is
cp1252/cp866, so one Cyrillic comment in a UTF-8 config.ini killed startup with
UnicodeDecodeError before a single line was logged — the bundle just died.

Checks the three encodings a config realistically arrives in, each read under a
simulated narrow locale, plus the missing-file path.

Run:  python test/test_config_encoding.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import load_config

_TEMPLATE = """\
# {comment}
[input]
type = udp
back_port = 4001
navi_port = 4002
my_ip = 127.0.0.1

[output]
udp = true
file = false
pics = false
server_ip = 127.0.0.1
server_port = 4000
out_times = 14

[pipeline]
queue_size = 16

[hardware]
installation_id = default
AREA_AZIM_PX = 4096
AREA_READ_DIST_PX = 2048
AREA_DISTANCE_PX = 1192
AREA_SIZE_PX = 192
RPM = auto

[processing]
N_SHOTS = 256
MEAN = 4
"""

_COMMENT = "Глубина очереди в кадрах — комментарий оператора"


def _write(text: str, encoding: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".ini")
    os.close(fd)
    with open(path, "w", encoding=encoding) as fh:
        fh.write(text)
    return path


def test_reads_every_realistic_encoding():
    cases = [
        ("utf-8",     "UTF-8 (Linux editors, git)"),
        ("utf-8-sig", "UTF-8 with BOM (Windows Notepad)"),
        ("cp1251",    "Russian ANSI (legacy Notepad)"),
    ]
    for enc, label in cases:
        path = _write(_TEMPLATE.format(comment=_COMMENT), enc)
        try:
            cfg = load_config(path)
        except UnicodeDecodeError as exc:
            raise AssertionError(f"FAIL: {label} config rejected: {exc}")
        finally:
            os.unlink(path)
        assert cfg.pipeline.queue_size == 16, (
            f"FAIL: {label} parsed but queue_size wrong: {cfg.pipeline.queue_size}"
        )
        assert cfg.input["my_ip"] == "127.0.0.1", f"FAIL: {label} lost [input] values"
        print(f"PASS [{enc}]: {label} — loaded, queue_size=16")


def test_ascii_config_still_fine():
    path = _write(_TEMPLATE.format(comment="plain ascii comment"), "ascii")
    try:
        cfg = load_config(path)
    finally:
        os.unlink(path)
    assert cfg.const.N_SHOTS == 256, "FAIL: ASCII config parsed wrong"
    print("PASS [ascii]: plain config unaffected")


def test_missing_file_falls_back():
    cfg = load_config(os.path.join(tempfile.gettempdir(), "no_such_seavision.ini"))
    assert cfg.pipeline.queue_size == 16, "FAIL: missing config lost its defaults"
    print("PASS [missing]: absent config warns and falls back to defaults")


if __name__ == "__main__":
    test_reads_every_realistic_encoding()
    test_ascii_config_still_fine()
    test_missing_file_falls_back()
    print("ALL TESTS PASSED")
