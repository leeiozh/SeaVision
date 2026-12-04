"""Verify independent LAN navigation forwarding (NMEA 0183 default + 28-byte binary).

Tests:
  1. pack_navi_packet / parse_navi_out_packet binary round-trip.
  2. pack_navi_nmea / parse_navi_nmea NMEA 0183 ($GPRMC+$HEHDT+$VWVHW) round-trip
     (checksums, signed lat/lon/spd, headings, UTC ms timestamp, NaN handling,
     minute rollover near 60.0).
  3. UdpInputSource forwards incoming type=1 Navi datagrams simultaneously to two
     LAN targets (default NMEA 0183 for OpenCPN/MWS + optional secondary target)
     WITHOUT any radar backscatter data, and keeps get_navi() updated.
  4. Malformed incoming packets do not break the forwarding thread.

Run:  python test/test_navi_forward.py
"""
import os
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.io.input import UdpInputSource
from src.io.structs import (
    Navi,
    ProtocolError,
    _NAV_PKT_FMT,
    _NAV_OUT_PKT_SIZE,
    _NAV_OUT_TYPE,
    pack_navi_nmea,
    pack_navi_packet,
    parse_navi_nmea,
    parse_navi_out_packet,
)


def _free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_pack_parse_roundtrip():
    src_navi = Navi(
        hdg=359.75,
        cog=123.45,
        spd=-1.25,
        sog=6.78,
        lat=-33.868820,
        lon=151.209296,
    )
    ts_in = 1796170000123

    # 1) Binary 28-byte type=2 round-trip
    raw_bin = pack_navi_packet(src_navi, utc_ms=ts_in)
    assert len(raw_bin) == _NAV_OUT_PKT_SIZE == 28, f"Expected 28 bytes, got {len(raw_bin)}"
    assert raw_bin[0] == _NAV_OUT_TYPE == 2, f"Expected type=2, got {raw_bin[0]}"

    ts_out, dst = parse_navi_out_packet(raw_bin)
    assert ts_out == ts_in
    assert abs(dst.hdg - src_navi.hdg) < 0.02
    assert abs(dst.cog - src_navi.cog) < 0.02
    assert abs(dst.spd - src_navi.spd) < 0.02
    assert abs(dst.sog - src_navi.sog) < 0.02
    assert abs(dst.lat - src_navi.lat) < 1e-5
    assert abs(dst.lon - src_navi.lon) < 1e-5

    # 2) NMEA 0183 ($GPRMC + $HEHDT + $VWVHW) round-trip
    raw_nmea = pack_navi_nmea(src_navi, utc_ms=ts_in)
    lines = raw_nmea.decode("ascii").split("\r\n")
    assert lines[-1] == "" and len(lines) == 4, f"Expected 3 CRLF lines, got {lines!r}"
    assert lines[0].startswith("$GPRMC,")
    assert lines[1].startswith("$HEHDT,")
    assert lines[2].startswith("$VWVHW,")

    ts_nmea, dst_nmea = parse_navi_nmea(raw_nmea)
    assert ts_nmea == ts_in, f"Expected {ts_in}, got {ts_nmea}"
    assert abs(dst_nmea.hdg - src_navi.hdg) < 0.01
    assert abs(dst_nmea.cog - src_navi.cog) < 0.01
    assert abs(dst_nmea.spd - src_navi.spd) < 0.002
    assert abs(dst_nmea.sog - src_navi.sog) < 0.002
    assert abs(dst_nmea.lat - src_navi.lat) < 1e-6
    assert abs(dst_nmea.lon - src_navi.lon) < 1e-6

    # Minute rollover near integer degree boundary (e.g. 59.9999999 deg -> must not emit 60.000000 min)
    edge_navi = Navi(hdg=0.0, cog=0.0, spd=0.0, sog=0.0, lat=59.9999999, lon=-179.9999999)
    _, dst_edge = parse_navi_nmea(pack_navi_nmea(edge_navi, utc_ms=ts_in))
    assert abs(dst_edge.lat - 60.0) < 1e-5
    assert abs(dst_edge.lon - (-180.0)) < 1e-5

    # Corrupted checksum must raise ProtocolError
    bad_nmea = raw_nmea[:-4] + b"FF\r\n" if not raw_nmea.endswith(b"FF\r\n") else raw_nmea[:-4] + b"00\r\n"
    try:
        parse_navi_nmea(bad_nmea)
        raise AssertionError("Expected ProtocolError on bad checksum")
    except ProtocolError:
        pass

    # NaN values must not crash packing in either format
    nan_navi = Navi(float("nan"), float("inf"), float("nan"), float("nan"), float("nan"), float("nan"))
    assert len(pack_navi_packet(nan_navi, utc_ms=0)) == 28
    assert pack_navi_nmea(nan_navi, utc_ms=0).startswith(b"$GPRMC,")
    print("PASS [roundtrip]: NMEA 0183 ($GPRMC+$HEHDT+$VWVHW) & 28-byte binary OK")


def test_independent_udp_forwarding():
    back_port = _free_udp_port()
    navi_in_port = _free_udp_port()

    # Bind two receivers: rx_nmea (OpenCPN / MWS NMEA) and rx_nmea2 (second unicast target)
    rx_nmea = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_nmea.bind(("127.0.0.1", 0))
    rx_nmea.settimeout(3.0)
    out_port1 = rx_nmea.getsockname()[1]

    rx_nmea2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_nmea2.bind(("127.0.0.1", 0))
    rx_nmea2.settimeout(3.0)
    out_port2 = rx_nmea2.getsockname()[1]

    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    src = UdpInputSource(
        my_ip="127.0.0.1",
        back_port=back_port,
        navi_port=navi_in_port,
        aap=64,
        ardp=64,
        navi_out_targets=[
            ("127.0.0.1", out_port1, "nmea"),
            ("127.0.0.1", out_port2, "nmea"),
        ],
    )

    try:
        # Send malformed garbage first — forwarder must survive
        tx.sendto(b"\x99\x00bad", ("127.0.0.1", navi_in_port))

        # Send valid 20-byte type=1 Navi packet (NO backscatter packets sent!)
        t_before_ms = int(time.time() * 1000)
        in_pkt = struct.pack(
            _NAV_PKT_FMT,
            1,
            int(round(4.12 * 100)),       # spd
            int(round(271.50 * 100)),     # hdg
            int(round(59.934280 * 1e6)),  # lat
            int(round(30.335099 * 1e6)),  # lon
            int(round(275.25 * 100)),     # cog
            int(round(5.40 * 100)),       # sog
        )
        tx.sendto(in_pkt, ("127.0.0.1", navi_in_port))

        data1, _ = rx_nmea.recvfrom(4096)
        data2, _ = rx_nmea2.recvfrom(4096)
        t_after_ms = int(time.time() * 1000)

        assert data1 == data2 and data1.startswith(b"$GPRMC,")
        utc_ms, fwd = parse_navi_nmea(data1)
        assert t_before_ms - 1000 <= utc_ms <= t_after_ms + 1000, (
            f"UTC timestamp out of range: {utc_ms} not in [{t_before_ms}, {t_after_ms}]"
        )
        assert abs(fwd.lat - 59.934280) < 1e-5
        assert abs(fwd.lon - 30.335099) < 1e-5
        assert abs(fwd.sog - 5.40) < 0.02
        assert abs(fwd.spd - 4.12) < 0.02
        assert abs(fwd.cog - 275.25) < 0.02
        assert abs(fwd.hdg - 271.50) < 0.02

        # get_navi() must also reflect the latest packet
        cur = src.get_navi()
        assert abs(cur.lat - 59.934280) < 1e-5
        assert abs(cur.hdg - 271.50) < 0.02

        # Send a 500-packet high-rate burst (simulating per-spoke radar nav packets):
        # rate limiter (default 2 Hz) must coalesce and NOT flood the LAN!
        time.sleep(0.6)
        for k in range(500):
            burst_pkt = struct.pack(
                _NAV_PKT_FMT, 1, 412, 27150, 59934280 + k, 30335099, 27525, 540
            )
            tx.sendto(burst_pkt, ("127.0.0.1", navi_in_port))
        time.sleep(0.7)

        rx_nmea.setblocking(False)
        burst_received = 0
        last_burst = None
        while True:
            try:
                last_burst, _ = rx_nmea.recvfrom(4096)
                burst_received += 1
            except BlockingIOError:
                break
        assert 1 <= burst_received <= 3, (
            f"Expected 500-pkt burst to be throttled to 1..3 LAN packets, got {burst_received}"
        )
        print(f"PASS [udp forward & throttle]: 500-pkt burst coalesced to {burst_received} NMEA packet(s)")
    finally:
        src.close()
        rx_nmea.close()
        rx_nmea2.close()
        tx.close()


if __name__ == "__main__":
    test_pack_parse_roundtrip()
    test_independent_udp_forwarding()
    print("ALL TESTS PASSED")
