import os
import select
import numpy as np
from glob import glob
from time import time
from threading import Thread, Event
from typing import List, Optional, Sequence, Tuple
from src.io.service import create_inp_socket, create_out_socket, SocketTimeout
from src.io.structs import Navi, BackData, BackPack, \
    parse_navi_packet, pack_navi_packet, pack_navi_nmea, parse_back_packet, ProtocolError, \
    _NAV_PKT_SIZE, _BCK_PKT_SIZE, _BCK_HEADER_SIZE, _BCK_PAYLOAD_SIZE, _BCK_TYPE_EXPECTED, \
    _BCK_HDR_STRUCT
from src.runtime.logger import setup_logger

log = setup_logger("input")


class InputSource:
    """Abstract base for all radar data sources.

    Subclasses must implement get_bck() and get_navi().
    get_bck() returns BackData with step==0.0 to signal end-of-file.
    """

    def get_bck(self) -> BackData:
        raise NotImplementedError

    def get_navi(self) -> Navi:
        raise NotImplementedError

    def close(self):
        raise NotImplementedError


class UdpInputSource(InputSource):
    """Live radar input over UDP.

    Assembles a full BackData frame (AAP azimuth lines × ARDP range bins) from
    the stream of 1032-byte backscatter packets.  Navigation packets are read
    non-blocking on the same call; the last valid Navi is returned if none
    arrive between two frames.

    get_bck() blocks until either all lines are received or a timeout/duplicate
    threshold is hit (indicating the next antenna rotation has started).
    """

    def __init__(self, my_ip, back_port, navi_port, aap, ardp,
                 navi_out_addr: Optional[Tuple[str, int]] = None,
                 navi_out_format: str = "nmea",
                 navi_out_targets: Optional[Sequence[Tuple[str, int, str]]] = None,
                 navi_out_hz: float = 2.0):
        # 32 MB receive buffer (~3.8 full rotations) absorbs OS scheduling & FFT bursts
        self.back_socket = create_inp_socket(my_ip, back_port, 32, warn_frame=True)
        self.navi_socket = create_inp_socket(my_ip, navi_port, 2, warn_frame=False)
        self.navi_socket.setblocking(False)
        self.curr_bck = BackData(step=1.875, pulse=0, bck=np.zeros((aap, ardp), dtype=np.uint8))
        self.curr_navi = Navi(hdg=0.0, cog=0.0, spd=0.0, sog=0.0, lat=0.0, lon=0.0)
        self.double_counter = 0
        self.ready_vec = np.zeros(aap, dtype=bool)
        self._pkt_buf = bytearray(2048)
        self._pkt_mv = memoryview(self._pkt_buf)

        targets: List[Tuple[str, int, str]] = []
        if navi_out_targets:
            for host, port, fmt in navi_out_targets:
                targets.append((str(host), int(port), str(fmt or "nmea").strip().lower()))
        elif navi_out_addr is not None:
            targets.append((str(navi_out_addr[0]), int(navi_out_addr[1]),
                            str(navi_out_format or "nmea").strip().lower()))

        self._navi_targets = targets
        self._navi_min_interval = (1.0 / float(navi_out_hz)) if (navi_out_hz and navi_out_hz > 0) else 0.0
        self._navi_out_sock = None
        self._navi_stop_ev = Event()
        self._navi_thread: Optional[Thread] = None

        if self._navi_targets:
            self._navi_out_sock = create_out_socket(0, 1)
            self._navi_thread = Thread(
                target=self._navi_forward_loop, name="NaviForward", daemon=True
            )
            self._navi_thread.start()
            desc = ", ".join(f"{h}:{p} ({fmt})" for h, p, fmt in self._navi_targets)
            rate_s = f"max {navi_out_hz:g} Hz" if self._navi_min_interval > 0 else "unthrottled"
            log.info(f"Navi forwarder started -> {desc} [{rate_s}]")

    def _navi_forward_loop(self):
        """Receive navigation packets, coalesce bursts, and forward at <= navi_out_hz.

        Radar grabbers (e.g. IceVision) may emit a type=1 navi packet per spoke
        (hundreds or thousands of packets/s).  Draining the socket non-blockingly
        and sleeping `_navi_min_interval` between sends keeps GIL contention near
        zero and prevents UDP broadcast storms on the ship LAN.
        """
        last_err_t = 0.0
        stat_t0 = time()
        stat_in = 0
        stat_out = 0
        logged_first_stat = False

        while not self._navi_stop_ev.is_set():
            try:
                rlist, _, _ = select.select([self.navi_socket], [], [], 0.5)
            except (OSError, ValueError):
                if self._navi_stop_ev.is_set():
                    break
                continue
            if not rlist:
                continue

            # Drain all queued packets in the kernel buffer; keep newest valid Navi
            latest_navi = None
            while True:
                try:
                    data, _addr = self.navi_socket.recvfrom(128)
                except BlockingIOError:
                    break
                except OSError:
                    break
                stat_in += 1
                if len(data) >= _NAV_PKT_SIZE and data[0] == 1:
                    try:
                        latest_navi = parse_navi_packet(data)
                    except ProtocolError:
                        continue

            if latest_navi is None:
                continue

            self.curr_navi = latest_navi
            ts_ms = int(round(time() * 1000))
            cache = {}
            for host, port, fmt in self._navi_targets:
                pkt = cache.get(fmt)
                if pkt is None:
                    pkt = pack_navi_packet(latest_navi, utc_ms=ts_ms) if fmt == "bin" else pack_navi_nmea(latest_navi, utc_ms=ts_ms)
                    cache[fmt] = pkt
                try:
                    self._navi_out_sock.sendto(pkt, (host, port))
                except BlockingIOError:
                    pass
                except OSError as exc:
                    now = time()
                    if now - last_err_t >= 30.0:
                        log.warning(f"Navi forward error to {host}:{port}: {exc}")
                        last_err_t = now
            stat_out += 1

            now_s = time()
            dt_stat = now_s - stat_t0
            if (not logged_first_stat and dt_stat >= 10.0) or dt_stat >= 300.0:
                in_hz = stat_in / dt_stat
                out_hz = stat_out / dt_stat
                if not logged_first_stat or in_hz > 20.0:
                    log.info(f"Navi stream rate: in={in_hz:.1f} pkt/s -> forwarded={out_hz:.1f} pkt/s")
                logged_first_stat = True
                stat_t0 = now_s
                stat_in = 0
                stat_out = 0

            if self._navi_min_interval > 0.0:
                self._navi_stop_ev.wait(self._navi_min_interval)

    def get_navi(self) -> Navi:
        """Return the latest valid navigation snapshot.

        When the independent NaviForward thread is active, curr_navi is updated
        continuously in the background; otherwise drain the non-blocking socket
        here and keep the newest valid packet.
        """
        if self._navi_thread is not None:
            return self.curr_navi

        last = None
        while True:
            try:
                data, _addr = self.navi_socket.recvfrom(_NAV_PKT_SIZE)
                last = parse_navi_packet(data)
            except BlockingIOError:
                break
            except ProtocolError:
                continue
        if last is not None:
            self.curr_navi = last
        return self.curr_navi

    def recv_back_once(self, bufsize: int = _BCK_PKT_SIZE,
                       timeout: Optional[float] = None) -> BackPack:
        """
        Receive one datagram and parse into BackPacket.
        Lets the socket timeout propagate (see SocketTimeout — its concrete class
        differs between Python versions), raises ProtocolError on parse error.
        """
        old_timeout = self.back_socket.gettimeout()
        try:
            self.back_socket.settimeout(timeout)
            data, _addr = self.back_socket.recvfrom(bufsize)
        finally:
            self.back_socket.settimeout(old_timeout)

        return parse_back_packet(data)

    def proc_back_packet(self, bpack: BackPack, ready_vec: np.ndarray, max_duplicates: int) -> int:
        """
        Update self.curr_bck using a parsed BackPacket.
        ready_vec is the boolean array tracking which lines are ready.
        Returns the current count of ready lines (or len(ready_vec) if duplicates reached).
        Side effects:
          - sets self.curr_bck.step and self.curr_bck.pulse
          - writes payload data into self.curr_bck.bck at the correct indices
          - updates self.double_counter / ready_vec similar to original behaviour
        """
        if bpack.num_line < 0 or bpack.num_line >= ready_vec.size:
            raise ProtocolError(f"num_line out of range: {bpack.num_line}")

        payload_arr = np.frombuffer(bpack.payload, dtype=np.uint8)
        start = bpack.part_index * _BCK_PAYLOAD_SIZE
        end = start + _BCK_PAYLOAD_SIZE

        self.curr_bck.bck[bpack.num_line, start:end] = payload_arr
        self.curr_bck.pulse = bpack.pulse
        self.curr_bck.step = bpack.step

        if bpack.part_index == 0:
            if ready_vec[bpack.num_line]:
                self.double_counter += 1
            else:
                ready_vec[bpack.num_line] = True

        if self.double_counter >= max_duplicates:
            return ready_vec.size

        return int(np.sum(ready_vec))

    def get_bck(self, *, overall_timeout: Optional[float] = 30.0, per_recv_timeout: Optional[float] = 2.0,
                max_duplicates: int = 4, max_attempts: Optional[int] = None) -> BackData:
        """
        Collect backscatter lines until every line has both parts received.

        Fast zero-allocation path:
          - sets socket timeout ONCE per frame (instead of twice per packet);
          - receives directly into preallocated bytearray via recvfrom_into;
          - tracks completion in O(1) counters (no per-packet np.sum over 4096 lines).
        """
        self.double_counter = 0
        bck_arr = self.curr_bck.bck
        n = bck_arr.shape[0]
        ready_vec = np.zeros(n, dtype=bool)   # p0 arrivals — duplicate detection
        part1_seen = np.zeros(n, dtype=bool)  # p1 arrivals — completion criterion
        n_p0 = 0
        n_ready = 0
        attempts = 0
        start_time = time()
        first_pkt_time = 0.0

        buf = self._pkt_buf
        payload_mv = self._pkt_mv[_BCK_HEADER_SIZE:_BCK_HEADER_SIZE + _BCK_PAYLOAD_SIZE]
        unpack_hdr = _BCK_HDR_STRUCT.unpack_from

        old_timeout = self.back_socket.gettimeout()
        init_timeout = per_recv_timeout
        if overall_timeout is not None:
            init_timeout = overall_timeout if per_recv_timeout is None else min(overall_timeout, per_recv_timeout)
        self.back_socket.settimeout(init_timeout)

        try:
            while n_ready < n and self.double_counter < max_duplicates:
                if max_attempts is not None and attempts >= max_attempts:
                    raise TimeoutError(f"Reached max_attempts={max_attempts} without collecting all lines")
                if overall_timeout is not None and (attempts & 0xFF) == 0 and attempts > 0:
                    if (time() - start_time) >= overall_timeout:
                        raise TimeoutError("Overall timeout expired while waiting for backscatter data")

                attempts += 1
                try:
                    nbytes, _addr = self.back_socket.recvfrom_into(buf)
                except SocketTimeout:
                    if overall_timeout is not None and (time() - start_time) >= overall_timeout:
                        raise TimeoutError("Overall timeout expired while waiting for backscatter data")
                    continue

                if nbytes != _BCK_PKT_SIZE:
                    continue

                type_field, num_line, step_mm, raw_part, _pad, pulse = unpack_hdr(buf, 0)
                if type_field != _BCK_TYPE_EXPECTED or num_line >= n:
                    continue
                part_index = raw_part - 1
                if part_index not in (0, 1):
                    continue

                if first_pkt_time == 0.0:
                    first_pkt_time = time()

                start = part_index * _BCK_PAYLOAD_SIZE
                bck_arr[num_line, start:start + _BCK_PAYLOAD_SIZE] = np.frombuffer(payload_mv, dtype=np.uint8)
                self.curr_bck.pulse = pulse
                self.curr_bck.step = step_mm * 0.001

                if part_index == 0:
                    if ready_vec[num_line]:
                        self.double_counter += 1
                    else:
                        ready_vec[num_line] = True
                        n_p0 += 1
                elif not part1_seen[num_line]:
                    part1_seen[num_line] = True
                    n_ready += 1
        finally:
            self.back_socket.settimeout(old_timeout)

        now_end = time()
        n_recv = n_ready
        if n_recv < n:
            pct = 100.0 * n_recv / n
            span_s = (now_end - first_pkt_time) if first_pkt_time > 0.0 else (now_end - start_time)
            print()
            log.warning(
                f"Frame incomplete: {n_recv}/{n} lines ({pct:.0f}%) — "
                f"p0={n_p0} p1={n_recv} dup={self.double_counter} span={span_s:.2f}s"
            )
        return BackData(self.curr_bck.step, self.curr_bck.pulse,
                        bck_arr.copy(), n_recv, recv_time=now_end)

    def close(self):
        self._navi_stop_ev.set()
        try:
            self.navi_socket.close()
        except Exception:
            pass
        if self._navi_thread is not None and self._navi_thread.is_alive():
            self._navi_thread.join(timeout=2.0)
        if self._navi_out_sock is not None:
            try:
                self._navi_out_sock.close()
            except Exception:
                pass
        try:
            self.back_socket.close()
        except Exception:
            pass


class NCInputSource(InputSource):
    """Read pre-recorded radar frames from a NetCDF file sequentially.

    get_bck() advances an internal frame index on each call and returns
    BackData with step=0.0 once all frames have been delivered (EOF sentinel).
    Navigation fields are read from matching dataset variables.
    """

    def __init__(self, file_path):
        from netCDF4 import Dataset
        self.file_path = file_path
        self.dataset = Dataset(file_path)
        self.curr_ind = -1

    def get_bck(self) -> BackData:
        self.curr_ind += 1
        if self.curr_ind >= self.dataset["time_radar"].shape[0]:
            return BackData(0, 0, np.array([0]))
        else:
            return BackData(1.875,  # self.dataset["step"][self.curr_ind],
                            1,  # self.dataset["pulse"][self.curr_ind]
                            self.dataset["bsktr_radar"][self.curr_ind])

    def get_navi(self) -> Navi:
        i = self.curr_ind
        return Navi(float(self.dataset["giro_radar"][i]),
                    float(self.dataset["cog_radar"][i]),
                    float(self.dataset["sog_radar"][i]),
                    float(self.dataset["sog_radar"][i]),
                    float(self.dataset["lat_radar"][i]),
                    float(self.dataset["lon_radar"][i]))

    def close(self):
        self.dataset.close()


def read_bt8(fname, radar_xdim=4096, radar_ydim=4096):
    """Parse one .bt8 binary file.

    Returns (hdg, cog, sog, step, lat, lon, image) where image has shape
    (radar_xdim, radar_ydim) uint8.  step is the range resolution [m/px]
    decoded from header byte 10 (lookup table: 0→3.75, 1→7.5, …, 7→1.875 m).
    """
    with open(fname, 'rb') as f:
        junk_chunk = f.read(64)
        head_byte = np.frombuffer(junk_chunk, dtype=np.uint8, count=23, offset=0)
        head_float = np.frombuffer(junk_chunk, dtype=float, count=-1, offset=0)

        dy = np.nan
        if head_byte[10] == 0:
            dy = 3.75
        elif head_byte[10] == 1:
            dy = 7.5
        elif head_byte[10] == 2:
            dy = 15.0
        elif head_byte[10] == 3:
            dy = 30.0
        elif head_byte[10] == 4:
            dy = 60.0
        elif head_byte[10] == 7:
            dy = 1.875

        one_turn = np.zeros((radar_xdim, radar_ydim), dtype=np.uint8)

        for i in range(radar_xdim):
            chunk = f.read(4096)
            junk_chunk = f.read(8)
            chunk_array = np.frombuffer(chunk, dtype=np.uint8, count=-1, offset=0)
            one_turn[i, :] = chunk_array[:radar_ydim]

    return head_float[3], head_float[6], head_float[7], dy, head_float[4], head_float[5], one_turn


class BT8InputSource(InputSource):
    """Read pre-recorded radar frames from a folder of .bt8 binary files.

    Files are sorted by name and processed in order from start_ind to end_ind.
    When the last file is reached get_bck() checks for newly added files
    (_rescan) and returns the EOF sentinel (step=0.0) if none are found.
    Navigation data is embedded in the .bt8 header.
    """

    def __init__(self, folder_path, aap, ardp, start_ind, end_ind, pulse):
        self.folder_path = folder_path
        self.pulse = pulse
        self.curr_ind = -1
        self.aap = aap
        self.ardp = ardp
        self.start_ind = start_ind
        self.end_ind = end_ind
        self.fnames = sorted(glob(os.path.join(folder_path, "*.bt8")))[start_ind:end_ind]
        self.gyro, self.cog, self.sog, self.dr, self.lat, self.lon = None, None, None, None, None, None
        log.info(f"BT8: found {len(self.fnames)} files in {folder_path}")

    def _rescan(self):
        new_files = sorted(glob(os.path.join(self.folder_path, "*.bt8")))[self.start_ind:self.end_ind]
        if len(new_files) > len(self.fnames):
            log.info(f"BT8: {len(new_files) - len(self.fnames)} new files found")
            self.fnames = new_files

    def get_bck(self) -> BackData:
        next_ind = self.curr_ind + 1
        if next_ind >= len(self.fnames):
            self._rescan()
        if next_ind >= len(self.fnames):
            # No new files — do not advance curr_ind, return EOF signal
            return BackData(0, 0, np.array([0]))

        self.curr_ind = next_ind
        self.gyro, self.cog, self.sog, self.dr, self.lat, self.lon, bcksctr = read_bt8(
            self.fnames[self.curr_ind], self.aap, self.ardp)
        return BackData(1.875, self.pulse, bcksctr)

    def get_navi(self) -> Navi:
        return Navi(self.gyro, self.cog, self.sog, self.sog, self.lat, self.lon)

    def close(self):
        pass
