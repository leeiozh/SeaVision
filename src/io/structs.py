import calendar
import numpy as np
from datetime import datetime, timezone
from time import time
from typing import Optional, Tuple
from struct import Struct, calcsize, pack, unpack, error


class ProtocolError(ValueError):
    """Raised when a raw UDP packet cannot be parsed or fails validation."""

    def __init__(self, message: str, data: Optional[bytes] = None):
        super().__init__(message)
        self.data = data

    def __str__(self):
        base = super().__str__()
        if self.data is not None:
            return f"{base} (data={self.data[:32]!r}{'...' if len(self.data) > 32 else ''})"
        return base


class BackData:
    """One complete antenna rotation of backscatter data.

    step       — range resolution [m/px], typically 1.875 m.
    pulse      — pulse length code: 1=SP, 2=MP, 3=LP.
    bck        — backscatter intensity in polar coordinates, shape (AAP, ARDP), dtype uint8.
    n_received — UDP only: number of azimuth lines actually received (< AAP means packet loss).
                 -1 when not tracked (NC / BT8 sources).
    recv_time  — wall-clock time [s] when the rotation finished (time.time()).
                 Set only by the live UDP source; 0.0 for file sources. Used by
                 the processor to estimate RPM from inter-frame intervals.

    EOF sentinel: step == 0.0 signals end-of-file from NCInputSource / BT8InputSource.
    """

    def __init__(self, step: float, pulse: int, bck: np.ndarray, n_received: int = -1,
                 recv_time: float = 0.0):
        self.step = step
        self.pulse = pulse
        self.bck = bck
        self.n_received = n_received
        self.recv_time = recv_time


# Struct format:
# <  little-endian
# B  1 byte type
# H  unsigned short (num_line) 2 bytes
# H  unsigned short (step) 2 bytes
# B  signed int (raw_part_value) 1 bytes
# B  padding byte
# B  signed int (pulse) 1 bytes
# H  unsigned short (backscatter line) 1024 bytes

_BCK_PKT_SIZE = 1032
_BCK_TYPE_EXPECTED = 8
_BCK_HEADER_SIZE = 8
_BCK_PAYLOAD_SIZE = 1024
_BCK_HDR_STRUCT = Struct('<BHHBBB')


class BackPack:
    """Parsed payload of one 1032-byte backscatter UDP packet.

    Each azimuth line is split into two packets (part_index 0 and 1), each
    carrying 512 uint8 range samples (half of the full ARDP extent).
    """

    def __init__(self, num_line: int, step: float, part_index: int, part_value: int, pulse: int, payload: bytes):
        self.num_line = num_line
        self.step = step
        self.part_index = part_index
        self.part_value = part_value
        self.pulse = pulse
        self.payload = payload


def parse_back_packet(pack: bytes) -> BackPack:
    """Parse a 1032-byte backscatter UDP packet into a BackPack.

    Raises ProtocolError if the size, type byte, or part index is invalid.
    """
    if len(pack) != _BCK_PKT_SIZE:
        raise ProtocolError(f"Backscatter packet wrong size: expected {_BCK_PKT_SIZE}, got {len(pack)}", pack)

    try:
        type_field, num_line, step_mm, raw_part_value, _pad, pulse = _BCK_HDR_STRUCT.unpack_from(pack, 0)
        step = step_mm / 1000.0
        payload = pack[_BCK_HEADER_SIZE:_BCK_HEADER_SIZE + _BCK_PAYLOAD_SIZE]
    except error as e:
        raise ProtocolError("Failed to unpack backscatter header", pack) from e

    if type_field != _BCK_TYPE_EXPECTED:
        raise ProtocolError(f"Unexpected backscatter packet type: {type_field}", pack)

    part_index = raw_part_value - 1

    if len(payload) != _BCK_PAYLOAD_SIZE:
        raise ProtocolError(f"Backscatter payload wrong size: {len(payload)}", payload)

    if part_index not in (0, 1):
        raise ProtocolError(f"Unexpected part index: {part_index} (raw {raw_part_value})", pack)

    return BackPack(num_line=num_line, step=step, part_index=part_index, part_value=raw_part_value, pulse=pulse,
                    payload=payload)


class Navi:
    """Navigation snapshot associated with one radar frame.

    hdg — gyro heading [°], 0–360.
    cog — course over ground [°], 0–360.
    spd — lag speed (water-relative) [m/s].
    sog — speed over ground [m/s].
    lat — latitude [°], −90 to +90.
    lon — longitude [°], −180 to +180.

    All angular fields use compass convention (0 = North, clockwise).
    sog and spd are in m/s — do not convert.
    """

    def __init__(self, hdg: float, cog: float, spd: float, sog: float, lat: float, lon: float):
        self.hdg = hdg
        self.cog = cog
        self.spd = spd
        self.sog = sog
        self.lat = lat
        self.lon = lon


# Struct format:
# <  little-endian
# B  1 byte type
# 3x  3 padding bytes (skipping bytes 1-3)
# h  signed short (spd) 2 bytes
# H  unsigned short (hdg) 2 bytes
# i  signed int (lat) 4 bytes
# i  signed int (lon) 4 bytes
# H  unsigned short (cog) 2 bytes
# H  unsigned short (sog) 2 bytes
_NAV_PKT_FMT = '<B3x h H i i H H'
_NAV_PKT_SIZE = calcsize(_NAV_PKT_FMT)  # 20


def parse_navi_packet(data: bytes) -> Navi:
    """Parse raw bytes into a Navi object. Raises ProtocolError on invalid input."""

    if len(data) < _NAV_PKT_SIZE:
        raise ProtocolError(f'Packet too short: expected {_NAV_PKT_SIZE}, got {len(data)}')

    try:
        type_field, spd_raw, hdg_raw, lat_raw, lon_raw, cog_raw, sog_raw = unpack(_NAV_PKT_FMT, data[:_NAV_PKT_SIZE])
    except error as e:
        raise ProtocolError("Failed to unpack backscatter header", data) from e

    if type_field != 1:
        raise ProtocolError(f'Unexpected packet type: {type_field}')

    spd = spd_raw / 100.0
    hdg = hdg_raw / 100.0
    lat = lat_raw / 1_000_000.0
    lon = lon_raw / 1_000_000.0
    cog = cog_raw / 100.0
    sog = sog_raw / 100.0

    # Validate ranges
    if not (-90.0 <= lat <= 90.0):
        raise ProtocolError(f'Latitude out of range: {lat}')
    if not (-180.0 <= lon <= 180.0):
        raise ProtocolError(f'Longitude out of range: {lon}')
    if not (0.0 <= cog <= 360.0):
        raise ProtocolError(f'COG out of range: {cog}')
    if not (0.0 <= hdg <= 360.0):
        raise ProtocolError(f'HDG out of range: {hdg}')

    return Navi(cog=cog, sog=sog, lat=lat, lon=lon, spd=spd, hdg=hdg)


# Outgoing navigation UDP packet (with PC UTC clock timestamp): 28 bytes
# <  little-endian
# B  1 byte  type = 2 (navi + UTC ms timestamp; raw input navi is type = 1, 20 bytes)
# 3x 3 bytes padding (0x00)
# Q  8 bytes utc_ms — UTC Unix timestamp in milliseconds
# h  2 bytes spd   — lag speed [m/s × 100], signed int16
# H  2 bytes hdg   — gyro heading [° × 100], uint16 (0..36000)
# i  4 bytes lat   — latitude [° × 1_000_000], signed int32
# i  4 bytes lon   — longitude [° × 1_000_000], signed int32
# H  2 bytes cog   — course over ground [° × 100], uint16 (0..36000)
# H  2 bytes sog   — speed over ground [m/s × 100], uint16
_NAV_OUT_TYPE = 2
_NAV_OUT_PKT_FMT = '<B3x Q h H i i H H'
_NAV_OUT_PKT_SIZE = calcsize(_NAV_OUT_PKT_FMT)  # 28


def _clamp_int(val: float, scale: float, lo: int, hi: int) -> int:
    if not np.isfinite(val):
        return 0
    return int(max(lo, min(hi, round(val * scale))))


def pack_navi_packet(navi: Navi, utc_ms: Optional[int] = None) -> bytes:
    """Pack a Navi snapshot + PC UTC clock timestamp (ms) into a 28-byte UDP packet."""
    ts_ms = int(round(time() * 1000)) if utc_ms is None else int(utc_ms)
    if ts_ms < 0:
        ts_ms = 0
    return pack(
        _NAV_OUT_PKT_FMT,
        _NAV_OUT_TYPE,
        ts_ms,
        _clamp_int(navi.spd, 100.0, -32768, 32767),
        _clamp_int(navi.hdg % 360.0 if np.isfinite(navi.hdg) else 0.0, 100.0, 0, 36000),
        _clamp_int(navi.lat, 1_000_000.0, -90_000_000, 90_000_000),
        _clamp_int(navi.lon, 1_000_000.0, -180_000_000, 180_000_000),
        _clamp_int(navi.cog % 360.0 if np.isfinite(navi.cog) else 0.0, 100.0, 0, 36000),
        _clamp_int(navi.sog, 100.0, 0, 65535),
    )


def parse_navi_out_packet(data: bytes) -> Tuple[int, Navi]:
    """Parse a 28-byte outgoing navigation packet into (utc_ms, Navi)."""
    if len(data) < _NAV_OUT_PKT_SIZE:
        raise ProtocolError(f'Navi-out packet too short: expected {_NAV_OUT_PKT_SIZE}, got {len(data)}')
    try:
        (type_field, utc_ms, spd_raw, hdg_raw,
         lat_raw, lon_raw, cog_raw, sog_raw) = unpack(_NAV_OUT_PKT_FMT, data[:_NAV_OUT_PKT_SIZE])
    except error as e:
        raise ProtocolError("Failed to unpack navi-out packet", data) from e

    if type_field != _NAV_OUT_TYPE:
        raise ProtocolError(f'Unexpected navi-out packet type: {type_field}')

    navi = Navi(
        spd=spd_raw / 100.0,
        hdg=hdg_raw / 100.0,
        lat=lat_raw / 1_000_000.0,
        lon=lon_raw / 1_000_000.0,
        cog=cog_raw / 100.0,
        sog=sog_raw / 100.0,
    )
    return utc_ms, navi


# Outgoing NMEA 0183 navigation bundle (OpenCPN + MWS compatible):
#   $GPRMC — UTC time/date (from PC clock), lat/lon, SOG [kn], COG [deg]
#   $HEHDT — true gyro heading [deg]
#   $VWVHW — true heading [deg] + water-relative lag speed STW [kn, km/h]
_NMEA_KNOT_MS = 1852.0 / 3600.0


def _nmea_sentence(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}\r\n"


def _deg_to_nmea(val: float, is_lon: bool) -> Tuple[str, str]:
    limit = 180.0 if is_lon else 90.0
    if not np.isfinite(val):
        val = 0.0
    val = max(-limit, min(limit, float(val)))
    if is_lon:
        hemi = "W" if val < 0.0 else "E"
    else:
        hemi = "S" if val < 0.0 else "N"
    abs_v = abs(val)
    deg = int(abs_v)
    mins = round((abs_v - deg) * 60.0, 6)
    if mins >= 60.0:
        mins -= 60.0
        deg += 1
    fmt_deg = f"{deg:03d}" if is_lon else f"{deg:02d}"
    return f"{fmt_deg}{mins:09.6f}", hemi


def _nmea_to_deg(raw: str, hemi: str) -> float:
    v = float(raw)
    deg = int(v // 100)
    mins = v - deg * 100.0
    out = deg + mins / 60.0
    if hemi in ("S", "W"):
        out = -out
    return out


def pack_navi_nmea(navi: Navi, utc_ms: Optional[int] = None) -> bytes:
    """Pack a Navi snapshot + PC UTC clock timestamp (ms) into NMEA 0183 ASCII
    sentences ($GPRMC + $HEHDT + $VWVHW) for OpenCPN and MWS.
    """
    ts_ms = int(round(time() * 1000)) if utc_ms is None else int(utc_ms)
    if ts_ms < 0:
        ts_ms = 0

    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    hhmmss = f"{dt.hour:02d}{dt.minute:02d}{dt.second:02d}.{ts_ms % 1000:03d}"
    ddmmyy = f"{dt.day:02d}{dt.month:02d}{dt.year % 100:02d}"

    pos_valid = bool(np.isfinite(navi.lat) and np.isfinite(navi.lon))
    status = "A" if pos_valid else "V"
    mode = "A" if pos_valid else "N"
    lat_s, ns = _deg_to_nmea(navi.lat, is_lon=False)
    lon_s, ew = _deg_to_nmea(navi.lon, is_lon=True)

    sog_ms = max(0.0, float(navi.sog)) if np.isfinite(navi.sog) else 0.0
    sog_kn = sog_ms / _NMEA_KNOT_MS
    cog_deg = (float(navi.cog) % 360.0) if np.isfinite(navi.cog) else 0.0
    hdg_deg = (float(navi.hdg) % 360.0) if np.isfinite(navi.hdg) else 0.0
    spd_ms = float(navi.spd) if np.isfinite(navi.spd) else 0.0
    spd_kn = spd_ms / _NMEA_KNOT_MS
    spd_kmh = spd_ms * 3.6

    rmc = _nmea_sentence(
        f"GPRMC,{hhmmss},{status},{lat_s},{ns},{lon_s},{ew},"
        f"{sog_kn:.3f},{cog_deg:.2f},{ddmmyy},,,{mode}"
    )
    hdt = _nmea_sentence(f"HEHDT,{hdg_deg:.2f},T")
    vhw = _nmea_sentence(
        f"VWVHW,{hdg_deg:.2f},T,,M,{spd_kn:.3f},N,{spd_kmh:.3f},K"
    )
    return (rmc + hdt + vhw).encode("ascii")


def parse_navi_nmea(data: bytes) -> Tuple[int, Navi]:
    """Parse an NMEA 0183 UDP datagram ($--RMC / $--HDT / $--VHW) into (utc_ms, Navi)."""
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ProtocolError("NMEA packet is not valid ASCII", data) from exc

    utc_ms = 0
    hdg = 0.0
    cog = 0.0
    spd = 0.0
    sog = 0.0
    lat = 0.0
    lon = 0.0
    parsed_any = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.startswith("$") or "*" not in line:
            raise ProtocolError(f"Malformed NMEA sentence: {line!r}", data)
        body, cs_str = line[1:].rsplit("*", 1)
        try:
            want_cs = int(cs_str[:2], 16)
        except ValueError as exc:
            raise ProtocolError(f"Invalid NMEA checksum hex: {line!r}", data) from exc
        got_cs = 0
        for ch in body:
            got_cs ^= ord(ch)
        if got_cs != want_cs:
            raise ProtocolError(
                f"NMEA checksum mismatch: got {got_cs:02X}, expected {want_cs:02X}", data
            )

        fields = body.split(",")
        tag = fields[0][-3:] if len(fields[0]) >= 5 else ""
        try:
            if tag == "RMC" and len(fields) >= 10:
                t_str, d_str = fields[1], fields[9]
                if len(t_str) >= 6 and len(d_str) == 6:
                    hh, mm = int(t_str[0:2]), int(t_str[2:4])
                    sec_f = float(t_str[4:])
                    sec_i = int(sec_f)
                    ms_i = int(round((sec_f - sec_i) * 1000.0))
                    dd, mo, yy = int(d_str[0:2]), int(d_str[2:4]), int(d_str[4:6])
                    year = (2000 + yy) if yy < 70 else (1900 + yy)
                    epoch_s = calendar.timegm((year, mo, dd, hh, mm, sec_i, 0, 0, 0))
                    utc_ms = epoch_s * 1000 + ms_i
                if fields[2] == "A" and fields[3] and fields[5]:
                    lat = _nmea_to_deg(fields[3], fields[4])
                    lon = _nmea_to_deg(fields[5], fields[6])
                if fields[7]:
                    sog = float(fields[7]) * _NMEA_KNOT_MS
                if fields[8]:
                    cog = float(fields[8]) % 360.0
                parsed_any = True
            elif tag == "HDT" and len(fields) >= 2 and fields[1]:
                hdg = float(fields[1]) % 360.0
                parsed_any = True
            elif tag == "VHW" and len(fields) >= 8:
                if fields[5]:
                    spd = float(fields[5]) * _NMEA_KNOT_MS
                elif fields[7]:
                    spd = float(fields[7]) / 3.6
                if fields[1] and hdg == 0.0:
                    hdg = float(fields[1]) % 360.0
                parsed_any = True
        except ValueError as exc:
            raise ProtocolError(f"Invalid numeric field in NMEA: {line!r}", data) from exc

    if not parsed_any:
        raise ProtocolError("No supported NMEA navigation sentences found", data)

    return utc_ms, Navi(hdg=hdg, cog=cog, spd=spd, sog=sog, lat=lat, lon=lon)


class Wave:
    """
    Wave system descriptor.
    t_p  — peak period [s]
    t_m  — mean period [s]
    d_p  — peak direction [deg]
    d_m  — mean direction [deg]
    """
    def __init__(self, snr: float = 0.0, swh: float = 0.0,
                 t_p: float = 0.0, t_m: float = 0.0,
                 d_p: float = 0.0, d_m: float = 0.0):
        self.snr = snr
        self.swh = swh
        self.t_p = t_p
        self.t_m = t_m
        self.d_p = d_p
        self.d_m = d_m

    def sum(self, other, size):
        """Accumulate other/size into self — one step of a running mean over `size` frames."""
        def _f(v):
            return v if np.isfinite(v) else 0.0
        return Wave(
            snr=self.snr + _f(other.snr) / size,
            swh=self.swh + _f(other.swh) / size,
            t_p=self.t_p + _f(other.t_p) / size,
            t_m=self.t_m + _f(other.t_m) / size,
            d_p=self.d_p + _f(other.d_p) / size,
            d_m=self.d_m + _f(other.d_m) / size,
        )

    def print(self):
        """Semicolon-separated string for the _params.csv row (CSVOutputSink)."""
        return (f"{self.swh:.2f};{self.t_p:.2f};"
                f"{self.d_p:.0f};{self.d_m:.0f};{self.t_m:.2f};")


class Output:
    """Averaged processing result ready for UDP/CSV transmission.

    Produced by Averager.get_mean() from the last MEAN WaveOutput frames.
    Spectral arrays are normalised to [0, 255].

    Key fields consumed by output sinks:
      pulse      — pulse length code (1/2/3 = SP/MP/LP).
      step       — range resolution [m/px].
      rps        — antenna rotation rate [rpm].
      ide_sys    — number of identified wave systems (0–3).
      n_dis      — quality flag: 1 = GOOD, 0 = BAD.
      wave_sum   — total sea state (swh, t_p, t_m, d_p, d_m).
      wave_win   — wind-sea component.
      wave_sw1/2 — swell components (sw1 shorter-period, sw2 longer-period).
      spec_1d    — 1-D frequency spectrum, shape (N_FREQ,), int [0–255].
      spec_2d    — directional spectrum, shape (N_DIRS, N_FREQ_2D), int [0–255],
                   row i = math direction i×10°, column j = frequency bin j.
      curr_speed — true ocean current speed [m/s], set after Averager by Processor.
      curr_dir   — true ocean current direction [°], compass convention.
      wspd       — wind speed estimate [m/s].
      wind_dir   — wind direction [°], math convention.

    Status fields (UDP protocol v2.0):
      algo_state — current processing stage for an external display module
                   (no console access): 0=waiting for data, 1=accumulating buffer,
                   2=processing/result ready, 3=reset/restart, 4=error.
      progress   — completion percent [0–100]: while accumulating the initial
                   buffer = index/N_SHOTS·100; in steady operation = frames since
                   last computation / out_times · 100.
    """

    def __init__(self, pulse: int, step: float, rps: float, n_in_win: float, n_wins: float, step_area: float,
                 n_area: float, n_start: float, cog_proc: float, sog_proc: float, max_sys: int, ide_sys: int,
                 wave_sum: Wave, wave_win: Wave, wave_sw1: Wave, wave_sw2: Wave, n_dis: int, spec_1d: np.ndarray,
                 spec_2d: np.ndarray, algo_state: int = 2, progress: int = 100):
        self.pulse = pulse
        self.step = step
        self.rps = rps
        self.n_in_win = n_in_win
        self.n_wins = n_wins
        self.step_area = step_area
        self.n_area = n_area
        self.n_start = n_start
        self.cog_proc = cog_proc
        self.sog_proc = sog_proc
        self.max_sys = max_sys
        self.ide_sys = ide_sys
        self.wave_sum = wave_sum
        self.wave_win = wave_win
        self.wave_sw1 = wave_sw1
        self.wave_sw2 = wave_sw2
        self.n_dis = n_dis
        self.spec_1d = spec_1d
        self.spec_2d = spec_2d
        self.algo_state = algo_state
        self.progress = progress

    @classmethod
    def status(cls, algo_state: int, progress: int, n_freq: int, n_dirs: int, n_freq_2d: int,
               pulse: int = 0, step: float = 0.0, rps: float = 0.0) -> "Output":
        """Build a lightweight status packet carrying only state/progress.

        All wave parameters and spectra are zero; only algo_state, progress and
        the basic frame descriptors (pulse/step/rps) are meaningful.  Emitted by
        the Manager as a heartbeat during waiting/accumulating phases so an
        external module can show current activity without console access.
        """
        return cls(
            pulse=pulse, step=step, rps=rps,
            n_in_win=0, n_wins=0, step_area=step, n_area=0, n_start=0,
            cog_proc=0, sog_proc=0, max_sys=3, ide_sys=0,
            wave_sum=Wave(), wave_win=Wave(), wave_sw1=Wave(), wave_sw2=Wave(),
            n_dis=0,
            spec_1d=np.zeros(n_freq, dtype=int),
            spec_2d=np.zeros((n_dirs, n_freq_2d), dtype=int),
            algo_state=algo_state, progress=int(progress),
        )


class WaveOutput:
    """Single-computation result stored in the Averager ring buffer.

    Holds wave parameters and un-normalised spectra for one processor cycle.
    Averager.get_mean() accumulates MEAN of these into a final Output object.

    Scalar environment fields (wspd, wind_dir, curr_speed, curr_dir) are stored
    here so the Averager can apply proper averaging (arithmetic or circular mean)
    across MEAN cycles independently from peak/system parameters.
    """

    def __init__(self, ide_sys, wave_sum, wave_win, wave_sw1, wave_sw2, spec_1d, spec_2d,
                 wspd: float = 0.0, wind_dir: float = 0.0,
                 curr_speed: float = 0.0, curr_dir: float = 0.0):
        self.ide_sys    = ide_sys
        self.wave_sum   = wave_sum
        self.wave_win   = wave_win
        self.wave_sw1   = wave_sw1
        self.wave_sw2   = wave_sw2
        self.spec_1d    = spec_1d
        self.spec_2d    = spec_2d
        self.wspd       = wspd
        self.wind_dir   = wind_dir
        self.curr_speed = curr_speed
        self.curr_dir   = curr_dir


class ProcessResult:
    """Single completed processing result passed from processor to output sinks."""
    __slots__ = ("output", "port", "navi", "is_status")

    def __init__(self, output: "Output", port: np.ndarray, navi: "Navi", is_status: bool = False):
        self.output = output
        self.port = port
        self.navi = navi
        self.is_status = is_status   # True = heartbeat/status packet (UDP only, skip CSV)
