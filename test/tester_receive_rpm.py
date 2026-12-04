"""
tester_receive_rpm.py — real-time RPM monitor for SeaVision UDP output.

Receives output packets from the processor and plots the `rpm` field
as a live rolling time-series with histogram and statistics panel.
Useful for validating auto-RPM estimation (config: RPM = auto).

Supports both protocols, auto-detected by packet size:
  new (v2.0, 1412 B): rpm at header field [3] as uint16 ×100
  old (1398 B):        rpm at header field [17] as uint16 ×1000

Usage:
    python test/tester_receive_rpm.py
    python test/tester_receive_rpm.py --ip 127.0.0.1 --port 4000 --expected-rpm 25
    python test/tester_receive_rpm.py --expected-rpm 65.6 --window 50
"""
import argparse
import collections
import socket
import struct
import time
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Protocol sizes and unpack formats ─────────────────────────────────────────
_NEW_PKT_SIZE   = 1412
_OLD_PKT_SIZE   = 1398
# new: type(B) pulse(B) step_mm(H) rpm_x100(H) → rpm = un[3] / 100
_NEW_HDR_FMT    = "<BBHH"
_NEW_HDR_BYTES  = struct.calcsize(_NEW_HDR_FMT)
# old: type(B) 17×H(..., rpm_x1000 at position 17) → rpm = un[17] / 1000
_OLD_HDR_FMT    = "<B17H"
_OLD_HDR_BYTES  = struct.calcsize(_OLD_HDR_FMT)

_RENDER_DT      = 0.15      # minimum seconds between plot redraws
_BG             = "#1a1a2e"
_PANEL          = "#16213e"
_GRID           = "#556688"
_FG             = "#cccccc"
_ACCENT         = "#5bc8f5"
_REF            = "#ff9f43"


def _parse_args():
    p = argparse.ArgumentParser(description="SeaVision · RPM monitor")
    p.add_argument("--ip",           default="127.0.0.1",
                   help="UDP listen address (default: 127.0.0.1)")
    p.add_argument("--port",  type=int, default=4000,
                   help="UDP listen port (default: 4000)")
    p.add_argument("--expected-rpm", type=float, default=None,
                   help="Expected antenna RPM — draws reference line and error column")
    p.add_argument("--window",  type=int, default=150,
                   help="Rolling history in packets (default: 150)")
    p.add_argument("--protocol", choices=["auto", "new", "old"], default="auto",
                   help="Protocol version; auto detects by packet size (default: auto)")
    return p.parse_args()


def _decode_rpm(data: bytes, protocol: str) -> Optional[float]:
    size = len(data)
    if protocol == "auto":
        if   size == _NEW_PKT_SIZE: protocol = "new"
        elif size == _OLD_PKT_SIZE: protocol = "old"
        else:                       return None
    if protocol == "new":
        if size < _NEW_HDR_BYTES:
            return None
        un = struct.unpack(_NEW_HDR_FMT, data[:_NEW_HDR_BYTES])
        if un[0] != 5:
            return None
        return un[3] / 100.0
    else:  # old
        if size < _OLD_HDR_BYTES:
            return None
        un = struct.unpack(_OLD_HDR_FMT, data[:_OLD_HDR_BYTES])
        if un[0] != 5:
            return None
        return un[17] / 1000.0


def _style_ax(ax):
    ax.set_facecolor(_PANEL)
    ax.tick_params(colors=_FG, direction="in", which="both")
    ax.spines[:].set_color(_GRID)
    ax.xaxis.label.set_color(_FG)
    ax.yaxis.label.set_color(_FG)


def _setup(window: int, expected_rpm: Optional[float]):
    fig = plt.figure(figsize=(14, 5.5), facecolor=_BG)
    gs  = fig.add_gridspec(1, 3, width_ratios=[2.8, 1.0, 1.0],
                           left=0.07, right=0.97, bottom=0.12, top=0.88, wspace=0.32)
    ax_ts   = fig.add_subplot(gs[0])
    ax_hist = fig.add_subplot(gs[1])
    ax_txt  = fig.add_subplot(gs[2])

    for ax in (ax_ts, ax_hist, ax_txt):
        _style_ax(ax)

    # ── time-series panel ─────────────────────────────────────────────────────
    ax_ts.set_xlabel("Packet index (rolling)")
    ax_ts.set_ylabel("RPM")
    ax_ts.set_xlim(0, window - 1)
    ax_ts.set_ylim(20, 30)
    ax_ts.grid(True, alpha=0.22, color=_GRID)
    ax_ts.yaxis.set_minor_locator(mticker.AutoMinorLocator(5))
    ax_ts.xaxis.set_minor_locator(mticker.AutoMinorLocator(5))

    ys = np.full(window, np.nan)
    (ts_line,) = ax_ts.plot(np.arange(window), ys,
                            color=_ACCENT, lw=1.5, zorder=3, label="RPM")

    ref_hline = None
    if expected_rpm is not None:
        ref_hline = ax_ts.axhline(expected_rpm, color=_REF, lw=1.4, ls="--",
                                  zorder=4, label=f"Expected {expected_rpm:.2f}")
        tol = expected_rpm * 0.005
        ax_ts.axhspan(expected_rpm - tol, expected_rpm + tol,
                      alpha=0.13, color=_REF, zorder=2, label="±0.5% band")
        ax_ts.legend(loc="upper right", fontsize=8, facecolor="#222244",
                     labelcolor=_FG, framealpha=0.7)

    ax_ts.set_title("RPM time series", color=_FG, fontsize=9, pad=4)

    # ── histogram panel ───────────────────────────────────────────────────────
    ax_hist.set_xlabel("Count")
    ax_hist.set_ylabel("RPM")
    ax_hist.grid(True, alpha=0.22, color=_GRID)
    ax_hist.set_title("Distribution", color=_FG, fontsize=9, pad=4)

    # ── stats text panel ──────────────────────────────────────────────────────
    ax_txt.axis("off")
    stats_text = ax_txt.text(0.04, 0.97, "Waiting…",
                             transform=ax_txt.transAxes,
                             va="top", ha="left",
                             fontfamily="monospace", fontsize=8.5,
                             color=_FG, linespacing=1.65)
    ax_txt.set_title("Statistics", color=_FG, fontsize=9, pad=4)

    fig.suptitle("SeaVision · RPM Monitor", color="#aabbdd", fontsize=11)
    plt.pause(0.05)

    return dict(fig=fig,
                ax_ts=ax_ts, ax_hist=ax_hist, ax_txt=ax_txt,
                ts_line=ts_line, ys=ys,
                stats_text=stats_text,
                window=window, expected_rpm=expected_rpm)


def _redraw(H, rpm_buf: collections.deque, packet_count: int):
    arr  = np.array(rpm_buf, dtype=float)
    n    = len(arr)
    win  = H["window"]
    exp  = H["expected_rpm"]

    # ── time-series ───────────────────────────────────────────────────────────
    ys = H["ys"]
    ys[:] = np.nan
    if n > 0:
        fill_start = max(0, win - n)
        ys[fill_start:] = arr[max(0, n - win):]
    H["ts_line"].set_ydata(ys)

    if n > 0:
        lo, hi = float(np.nanmin(ys[~np.isnan(ys)])), float(np.nanmax(ys[~np.isnan(ys)]))
    else:
        lo, hi = 24.0, 26.0
    if exp is not None:
        lo, hi = min(lo, exp), max(hi, exp)
    pad = max((hi - lo) * 0.35, 0.3)
    H["ax_ts"].set_ylim(lo - pad, hi + pad)

    # ── histogram ─────────────────────────────────────────────────────────────
    ax_h = H["ax_hist"]
    ax_h.cla()
    _style_ax(ax_h)
    ax_h.set_xlabel("Count", color=_FG)
    ax_h.set_ylabel("RPM",   color=_FG)
    ax_h.grid(True, alpha=0.22, color=_GRID)
    ax_h.set_title("Distribution", color=_FG, fontsize=9, pad=4)
    if n > 1:
        ax_h.hist(arr, bins=min(n, 40), color=_ACCENT, edgecolor="#223355",
                  alpha=0.85, orientation="horizontal")
        if exp is not None:
            tol = exp * 0.005
            ax_h.axhline(exp, color=_REF, lw=1.4, ls="--")
            ax_h.axhspan(exp - tol, exp + tol, alpha=0.13, color=_REF)
        if n > 0:
            ax_h.set_ylim(lo - pad, hi + pad)

    # ── statistics text ───────────────────────────────────────────────────────
    if n > 0:
        mean_r = float(np.mean(arr))
        std_r  = float(np.std(arr))
        mn, mx = float(np.min(arr)), float(np.max(arr))

        lines = [
            f"Packets:  {packet_count}",
            f"Window:   {n}/{win}",
            "",
            f"Mean:  {mean_r:>9.3f} RPM",
            f"Std:   {std_r:>9.4f} RPM",
            f"Min:   {mn:>9.3f} RPM",
            f"Max:   {mx:>9.3f} RPM",
            f"Range: {mx - mn:>9.4f} RPM",
        ]
        if exp is not None and exp > 0:
            err_pct = (mean_r - exp) / exp * 100
            err_abs = mean_r - exp
            ok = abs(err_pct) < 0.5
            lines += [
                "",
                f"Expected: {exp:.2f} RPM",
                f"Error:  {err_abs:>+8.4f} RPM",
                f"        {err_pct:>+8.3f}%",
                f"Within ±0.5%: {'YES ✓' if ok else 'NO  ✗'}",
            ]
        lines += ["", "— last 8 packets —"]
        for r in arr[-8:]:
            marker = ""
            if exp is not None and abs(r - exp) / exp > 0.005:
                marker = " !"
            lines.append(f"  {r:.3f}{marker}")

        H["stats_text"].set_text("\n".join(lines))
    else:
        H["stats_text"].set_text("Waiting for packets…")

    H["fig"].canvas.draw()
    H["fig"].canvas.flush_events()


def main():
    args = _parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.ip, args.port))
    sock.settimeout(0.5)

    print(f"Listening on {args.ip}:{args.port}  protocol={args.protocol}")
    if args.expected_rpm:
        print(f"Reference RPM: {args.expected_rpm:.2f}  (±0.5% = "
              f"{args.expected_rpm * 0.005:.3f} RPM)")
    print(f"{'#':>6}  {'RPM':>8}  {'mean':>8}  {'std':>8}  {'err%':>7}")
    print("-" * 52)

    rpm_buf     = collections.deque(maxlen=args.window)
    packet_count = 0
    last_render  = [0.0]

    H = _setup(args.window, args.expected_rpm)

    while True:
        try:
            data, _ = sock.recvfrom(max(_NEW_PKT_SIZE, _OLD_PKT_SIZE) + 64)
        except TimeoutError:
            now = time.monotonic()
            if now - last_render[0] >= _RENDER_DT:
                last_render[0] = now
                _redraw(H, rpm_buf, packet_count)
            continue

        rpm = _decode_rpm(data, args.protocol)
        if rpm is None:
            print(f"  [!] unknown packet size={len(data)}")
            continue

        packet_count += 1
        rpm_buf.append(rpm)
        arr = np.array(rpm_buf)
        mean_r = float(np.mean(arr))
        std_r  = float(np.std(arr)) if len(arr) > 1 else 0.0

        err_str = ""
        if args.expected_rpm and args.expected_rpm > 0:
            err_pct = (rpm - args.expected_rpm) / args.expected_rpm * 100
            err_str = f"  {err_pct:>+7.3f}%"

        print(f"{packet_count:>6}  {rpm:>8.3f}  {mean_r:>8.3f}  {std_r:>8.4f}{err_str}")

        now = time.monotonic()
        if now - last_render[0] >= _RENDER_DT:
            last_render[0] = now
            _redraw(H, rpm_buf, packet_count)


if __name__ == "__main__":
    main()
