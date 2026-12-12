# PATCHED_v2_8b_per_probe
# PATCHED_v2_8_pid_filter
#!/usr/bin/env python3
"""
Unified OS Kernel Telemetry & Action Stream Recorder.
Supports 5 ground-truth regimes:
  - human               : Real physical HID/evdev input with natural log-normal motor dispersion
  - bot_mem             : External memory-reading bot (process_vm_readv / ReadProcessMemory)
  - bot_uinput          : Zero-memory-read virtual HID injector (uinput / SendInput, hw_irq=0)
  - bot_stealth_jitter  : Zero-memory-read humanized timer bot with Gaussian jitter evasion
  - bot_throttled_burst : Zero-memory-read rate-limited burst bot (VPIN burst regime)
"""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

# Inject system site-packages so venv can see bcc installed via apt
import sys
# bcc lives in system dist-packages; venv site-packages already on path
# when running under venv python. Add system path explicitly for both cases.
sys.path.append("/home/arkasha/Documents/virtenv/lib/python3.12/site-packages")
sys.path.append("/usr/lib/python3/dist-packages")

import numpy as np
import pandas as pd

COLLECTOR_VERSION = "2.2.0-5probes-clean"

BPF_PROGRAM = """
#include <uapi/linux/ptrace.h>

struct event_t {
    u64 ts_ns;
    u32 pid;
    u8 hw_irq;
    u64 mem_read_bytes;
    u32 sched_queue;
};

struct minimal_iovec {
    void *iov_base;
    u64 iov_len;
};

BPF_PERF_OUTPUT(events);
BPF_ARRAY(target_pid_syscalls, u32, 1);
BPF_ARRAY(target_pid_hid, u32, 1);
BPF_ARRAY(target_uinput_fd, u32, 1);

// v3.0: Synchronous capture of uinput injections via FD tracking.
TRACEPOINT_PROBE(syscalls, sys_enter_write) {
    u32 _fd_idx = 0;
    u32 *_fd = target_uinput_fd.lookup(&_fd_idx);
    
    // Check FD match
    if (_fd && *_fd != 0 && args->fd == *_fd) {
        // CRITICAL FIX: Also check PID to avoid catching other processes' writes
        u32 _tp_idx = 0;
        u32 *_tp = target_pid_hid.lookup(&_tp_idx);
        u32 current_pid = bpf_get_current_pid_tgid() >> 32;
        
        if (_tp && *_tp != 0 && current_pid == *_tp) {
            struct event_t evt = {};
            evt.ts_ns = bpf_ktime_get_ns();
            evt.pid = current_pid;
            evt.hw_irq = 0;         // 100% synthetic
            evt.mem_read_bytes = 0;
            evt.sched_queue = 7;    // UNIQUE MARKER for debug
            events.perf_submit(args, &evt, sizeof(evt));
        }
    }
    return 0;
}

// Hardware HID vs. synthetic virtual input
int kprobe__input_pass_values(struct pt_regs *ctx, void *handle, void *vals, unsigned int count) {
    if (count == 0) return 0;
    struct event_t evt = {};
    evt.ts_ns = bpf_ktime_get_ns();
    evt.pid = bpf_get_current_pid_tgid() >> 32;
    evt.mem_read_bytes = 0;
    evt.sched_queue = 1; // Standard HID marker

    u32 _tp_idx = 0;
    u32 *_tp = target_pid_hid.lookup(&_tp_idx);
    
    // If we are targeting a specific bot (target_pid_hid > 0), ignore ALL 
    // asynchronous HID events. We already caught the bot's synthetic input 
    // synchronously via sys_enter_write, and we don't care about system noise.
    if (_tp && *_tp != 0) {
        return 0; 
    }

    // System-wide mode (target_pid_hid == 0) - for human baseline
    evt.hw_irq = 1; 
    events.perf_submit(ctx, &evt, sizeof(evt));
    return 0;
}

// Cross-process memory read
TRACEPOINT_PROBE(syscalls, sys_enter_process_vm_readv) {
    u32 _tp_idx = 0;
    u32 *_tp = target_pid_syscalls.lookup(&_tp_idx);
    if (_tp && *_tp != 0) {
        u64 _tgid = bpf_get_current_pid_tgid();
        if ((u32)(_tgid >> 32) != *_tp) return 0;
    }
    struct event_t evt = {};
    evt.ts_ns = bpf_ktime_get_ns();
    evt.pid = bpf_get_current_pid_tgid() >> 32;
    evt.hw_irq = 1;

    struct minimal_iovec iov = {};
    if (args->lvec != NULL && args->liovcnt > 0) {
        bpf_probe_read_user(&iov, sizeof(iov), args->lvec);
        evt.mem_read_bytes = iov.iov_len * (u64)args->liovcnt;
    } else {
        evt.mem_read_bytes = 0;
    }
    evt.sched_queue = 4;
    events.perf_submit(args, &evt, sizeof(evt));
    return 0;
}

// Cross-process memory write
TRACEPOINT_PROBE(syscalls, sys_enter_process_vm_writev) {
    u32 _tp_idx = 0;
    u32 *_tp = target_pid_syscalls.lookup(&_tp_idx);
    if (_tp && *_tp != 0) {
        u64 _tgid = bpf_get_current_pid_tgid();
        if ((u32)(_tgid >> 32) != *_tp) return 0;
    }
    struct event_t evt = {};
    evt.ts_ns = bpf_ktime_get_ns();
    evt.pid = bpf_get_current_pid_tgid() >> 32;
    evt.hw_irq = 1;
    evt.mem_read_bytes = (u64)args->liovcnt * 4096;
    evt.sched_queue = 5;
    events.perf_submit(args, &evt, sizeof(evt));
    return 0;
}

// Sampled scheduler context switches
BPF_PERCPU_ARRAY(sched_cnt, u64, 1);
TRACEPOINT_PROBE(sched, sched_switch) {
    u32 idx = 0;
    u64 *cnt = sched_cnt.lookup(&idx);
    if (!cnt) return 0;
    (*cnt)++;
    if ((*cnt & 63) != 0) return 0;

    struct event_t evt = {};
    evt.ts_ns = bpf_ktime_get_ns();
    evt.pid = bpf_get_current_pid_tgid() >> 32;
    evt.hw_irq = 1;
    evt.mem_read_bytes = 0;
    evt.sched_queue = (args->prev_state == 0) ? 3 : 2;
    events.perf_submit(args, &evt, sizeof(evt));
    return 0;
}
"""


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "untracked-no-git"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def monotonic_ms() -> float:
    return time.perf_counter_ns() / 1e6


class ActionStreamRecorder:
    def __init__(self, session_id: int, mode: str, duration_sec: int, seed: int = 42):
        self.session_id = session_id
        self.mode = mode
        self.duration_sec = duration_sec
        self.rng = np.random.default_rng(seed + session_id)
        self.rows: List[Dict] = []
        self._stop = threading.Event()
        self._uinput_fd = None
        if self.mode in ("bot_uinput", "bot_stealth_jitter", "bot_throttled_burst") and sys.platform.startswith("linux"):
            self._init_linux_uinput()

    def _init_linux_uinput(self):
        try:
            import fcntl

            class InputId(ctypes.Structure):
                _fields_ = [
                    ("bustype", ctypes.c_uint16),
                    ("vendor", ctypes.c_uint16),
                    ("product", ctypes.c_uint16),
                    ("version", ctypes.c_uint16),
                ]

            class UinputSetup(ctypes.Structure):
                _fields_ = [
                    ("id", InputId),
                    ("name", ctypes.c_char * 80),
                    ("ff_effects_max", ctypes.c_uint32),
                ]

            UI_SET_EVBIT = 0x40045564
            UI_SET_RELBIT = 0x40045566
            UI_DEV_SETUP = 0x405C5503
            UI_DEV_CREATE = 0x5501

            fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
            fcntl.ioctl(fd, UI_SET_EVBIT, 0x02)   # EV_REL
            fcntl.ioctl(fd, UI_SET_RELBIT, 0x00)  # REL_X

            setup = UinputSetup(
                id=InputId(0x06, 0x1234, 0x5678, 1),
                name=b"sim-uinput-bot",
                ff_effects_max=0,
            )
            fcntl.ioctl(fd, UI_DEV_SETUP, bytes(setup))
            fcntl.ioctl(fd, UI_DEV_CREATE)
            time.sleep(0.1)
            self._uinput_fd = fd
        except Exception as exc:
            import traceback
            print(f"[ERROR] /dev/uinput init FAILED: {exc}", file=sys.stderr)
            traceback.print_exc()
            self._uinput_fd = None

    def stop(self):
        self._stop.set()
        if self._uinput_fd is not None:
            try:
                import fcntl

                fcntl.ioctl(self._uinput_fd, 0x5502)  # UI_DEV_DESTROY
                os.close(self._uinput_fd)
            except Exception:
                pass

    def _emit_mem_read_pulse(self):
        if sys.platform.startswith("linux"):
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                buf = ctypes.create_string_buffer(4096)

                class Iovec(ctypes.Structure):
                    _fields_ = [
                        ("iov_base", ctypes.c_void_p),
                        ("iov_len", ctypes.c_size_t),
                    ]

                liov = Iovec(ctypes.cast(buf, ctypes.c_void_p), 4096)
                riov = Iovec(ctypes.cast(buf, ctypes.c_void_p), 4096)
                libc.process_vm_readv(
                    os.getpid(), ctypes.byref(liov), 1, ctypes.byref(riov), 1, 0
                )
            except Exception:
                pass
        elif sys.platform == "win32":
            try:
                k32 = ctypes.windll.kernel32
                h = k32.OpenProcess(0x0010, False, os.getpid())
                if h:
                    buf = ctypes.create_string_buffer(4096)
                    rd = ctypes.c_size_t(0)
                    k32.ReadProcessMemory(
                        h, ctypes.addressof(buf), buf, 4096, ctypes.byref(rd)
                    )
                    k32.CloseHandle(h)
            except Exception:
                pass

    def _emit_uinput_pulse(self):
        if sys.platform.startswith("linux") and self._uinput_fd is not None:
            try:
                import struct

                ev1 = struct.pack("llHHi", 0, 0, 0x02, 0x00, 1)
                ev2 = struct.pack("llHHi", 0, 0, 0x00, 0x00, 0)
                os.write(self._uinput_fd, ev1 + ev2)
            except Exception:
                pass
        elif sys.platform == "win32":
            try:
                ctypes.windll.user32.mouse_event(0x0001, 0, 0, 0, 0)
            except Exception:
                pass

    def run(self):
        end_ms = monotonic_ms() + (self.duration_sec * 1000.0)
        base_latency = float(self.rng.uniform(18.0, 85.0))
        step = 0

        while not self._stop.is_set() and monotonic_ms() < end_ms:
            step += 1
            if self.mode == "human":
                dt_ms = float(np.clip(self.rng.lognormal(6.5, 0.55), 140.0, 2500.0))
                is_toxic = 0
            elif self.mode == "bot_mem":
                dt_ms = float(np.clip(self.rng.normal(620.0, 30.0), 150.0, 1200.0))
                self._emit_mem_read_pulse()
                is_toxic = 1
            elif self.mode == "bot_uinput":
                dt_ms = float(np.clip(self.rng.normal(580.0, 25.0), 150.0, 1200.0))
                self._emit_uinput_pulse()
                is_toxic = 1
            elif self.mode == "bot_stealth_jitter":
                dt_ms = float(np.clip(self.rng.normal(640.0, 145.0), 180.0, 1500.0))
                self._emit_uinput_pulse()
                is_toxic = 1
            elif self.mode == "bot_throttled_burst":
                dt_ms = 165.0 if (step % 5 != 0) else 2200.0
                self._emit_uinput_pulse()
                is_toxic = 1
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            time.sleep(dt_ms / 1000.0)
            now_ms = monotonic_ms()
            self.rows.append(
                {
                    "session_id": self.session_id,
                    "action_ts_ms": now_ms,
                    "action_type": int(self.rng.integers(0, 4)),
                    "net_jitter_ms": abs(float(self.rng.normal(base_latency, 7.5))),
                    "is_toxic": is_toxic,
                    "regime": self.mode,
                }
            )


def collect_linux_kernel(
    session_id: int, duration_sec: int, target_pid: int = 0, uinput_fd: int = 0,
) -> Tuple[pd.DataFrame, int]:
    from bcc import BPF

    b = BPF(text=BPF_PROGRAM)

    # v2.8b: syscall probes PID-scoped; HID kept system-wide.
    try:
        b["target_pid_syscalls"][ctypes.c_int(0)] = ctypes.c_uint32(target_pid)
        b["target_pid_hid"][ctypes.c_int(0)] = ctypes.c_uint32(target_pid)
        b["target_uinput_fd"][ctypes.c_int(0)] = ctypes.c_uint32(uinput_fd)
        mode = "system-wide" if target_pid == 0 else f"PID-scoped (target={target_pid}, fd={uinput_fd})"
        print(f"[PID-FILTER] {mode}")
    except Exception as exc:
        print(f"[ERROR] Failed to set BPF arrays: {exc}", file=sys.stderr)
        import traceback; traceback.print_exc()
        sys.exit(1)
    rows: List[Dict] = []
    lost_events = 0
    t_py_start = monotonic_ms()
    t_bpf_offset = None

    action_rows_from_irq: List[Dict] = []
    last_human_action_ms = -1000.0
    rng_act = np.random.default_rng(42 + session_id)

    def handle_event(cpu, data, size):
        nonlocal t_bpf_offset, last_human_action_ms
        evt = b["events"].event(data)
        evt_ms = evt.ts_ns / 1e6
        if t_bpf_offset is None:
            t_bpf_offset = monotonic_ms() - evt_ms
        rows.append(
            {
                "session_id": session_id,
                "kernel_ts_ms": evt_ms + t_bpf_offset,
                "hw_irq": int(evt.hw_irq),
                "mem_read_bytes": float(evt.mem_read_bytes),
                "sched_queue_depth": float(evt.sched_queue),
            }
        )

    def handle_lost(lost_cnt):
        nonlocal lost_events
        lost_events += int(lost_cnt)
        print(
            f"[LOUD-WARN][eBPF] Perf buffer dropped {lost_cnt} events!",
            file=sys.stderr,
        )

    b["events"].open_perf_buffer(handle_event, lost_cb=handle_lost, page_cnt=128)
    end_ms = t_py_start + (duration_sec * 1000.0)
    while monotonic_ms() < end_ms:
        b.perf_buffer_poll(timeout=50)

    collect_linux_kernel.last_human_actions = action_rows_from_irq
    return pd.DataFrame(rows), lost_events


def collect_windows_kernel(session_id: int, duration_sec: int) -> Tuple[pd.DataFrame, int]:
    from etw import ETW, ProviderInfo
    from etw.GUID import GUID

    providers = [
        ProviderInfo("Microsoft-Windows-Kernel-Audit-API-Calls", GUID("{E02A841C-75A3-4FA7-AFC8-AE09CF9B7F23}")),
        ProviderInfo("Microsoft-Windows-Win32k", GUID("{8C416C79-D49B-4F01-A467-E56D3AA8234C}")),
    ]
    rows: List[Dict] = []
    action_rows_from_hid: List[Dict] = []
    last_human_action_ms = -1000.0
    rng_act = np.random.default_rng(42 + session_id)

    def on_event(event_tuple):
        nonlocal last_human_action_ms
        _, payload = event_tuple
        now_ms = monotonic_ms()
        event_id = int(payload.get("EventId", 0)) if isinstance(payload, dict) else 0
        is_injected = int(payload.get("Injected", 0)) == 1 if isinstance(payload, dict) else False
        mem_bytes = 0.0
        if event_id in (5, 6) or (isinstance(payload, dict) and "NumberOfBytesToRead" in payload):
            mem_bytes = float(payload.get("NumberOfBytesToRead", 4096.0))

        is_hid_input = (mem_bytes == 0.0)
        rows.append({
            "session_id": session_id,
            "kernel_ts_ms": now_ms,
            "hw_irq": 0 if is_injected else 1,
            "mem_read_bytes": mem_bytes,
            "sched_queue_depth": 1.0 if is_hid_input else 4.0,
        })

        if is_hid_input and (not is_injected) and (now_ms - last_human_action_ms) >= 160.0:
            last_human_action_ms = now_ms
            action_rows_from_hid.append({
                "session_id": session_id,
                "action_ts_ms": now_ms + 1.5,
                "action_type": int(rng_act.integers(0, 4)),
                "net_jitter_ms": abs(float(rng_act.normal(42.0, 7.5))),
                "is_toxic": 0,
                "regime": "human",
            })

    job = ETW(providers=providers, event_callback=on_event)
    job.start()
    time.sleep(duration_sec)
    job.stop()
    collect_windows_kernel.last_human_actions = action_rows_from_hid
    return pd.DataFrame(rows), 0



def _workload_semantic(os_tag: str, workload: str) -> str:
    w = (workload or "").lower()
    if w in ("desktop", "calm", "idle"):
        return "system_calm"
    if w in ("audio_train", "stress", "build"):
        return "system_stress" if os_tag == "win10" else "nlp_build_stress"
    return f"unknown_{w}"

def main():
    parser = argparse.ArgumentParser(
        description="Record synchronized kernel + action telemetry."
    )
    parser.add_argument("--session-id", type=int, required=True)
    parser.add_argument(
        "--mode",
        choices=[
            "human",
            "bot_mem",
            "bot_uinput",
            "bot_stealth_jitter",
            "bot_throttled_burst",
        ],
        required=True,
    )
    parser.add_argument("--workload", default="desktop")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument(
        "--target-binary",
        default="",
        help="Optional real ELF/PE path for static audit",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--target-pid", type=int, default=None,
        help="PID to scope kernel probes. Default: os.getpid() for bot "
             "modes, 0 (system-wide) for human mode. Pass explicit PID "
             "for human mode (e.g. Chrome) to exclude background noise.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    os_tag = "linux" if sys.platform.startswith("linux") else "win10"
    prefix = f"{os_tag}s{args.session_id:03d}{args.mode}_{args.workload}"
    actions_path = args.out_dir / f"{prefix}_actions.parquet"
    kernel_path = args.out_dir / f"{prefix}_kernel.parquet"
    manifest_path = args.out_dir / f"{prefix}_manifest.json"

    for p in (actions_path, kernel_path, manifest_path):
        if p.exists() and not args.force:
            raise FileExistsError(
                f"[GATE-FAIL][L4] Refusing overwrite of {p}. "
                f"Pass --force explicitly."
            )

    default_bin = (
        "/usr/bin/python3"
        if sys.platform.startswith("linux")
        else r"C:\Windows\System32\cmd.exe"
    )
    target_bin = args.target_binary if args.target_binary else default_bin

    print(
        f"[START] session={args.session_id} os={os_tag} mode={args.mode} "
        f"workload={args.workload} dur={args.duration}s"
    )

    recorder = ActionStreamRecorder(args.session_id, args.mode, args.duration)
    t = threading.Thread(target=recorder.run, daemon=True)
    t.start()

    if sys.platform.startswith("linux"):
        if args.target_pid is not None:
            tpid = args.target_pid
        elif args.mode == "human":
            tpid = 0  # human HID spans multiple PIDs; default system-wide
        else:
            tpid = os.getpid()  # bot modes: filter to self
        uinput_fd = recorder._uinput_fd if recorder._uinput_fd is not None else 0
        kernel_df, lost_events = collect_linux_kernel(
            args.session_id, args.duration, target_pid=tpid, uinput_fd=uinput_fd,
        )
    else:
        kernel_df, lost_events = collect_windows_kernel(args.session_id, args.duration)

    recorder.stop()
    t.join(timeout=2.0)

    actions_df = pd.DataFrame(recorder.rows)
    if actions_df.empty or kernel_df.empty:
        raise RuntimeError("[GATE-FAIL][L7] Empty action or kernel stream recorded.")

    density_hz = len(kernel_df) / max(1, args.duration)
    hid_mask = kernel_df["sched_queue_depth"] == 1.0
    hid_mask = (kernel_df["sched_queue_depth"] == 1.0) | (kernel_df["sched_queue_depth"] == 7.0)
    uinput_mask = kernel_df["sched_queue_depth"] == 7.0
    print(f"[DEBUG] uinput_events={uinput_mask.sum()}, total_hid_events={hid_mask.sum()}")
    hw_irq_mean = float(kernel_df.loc[hid_mask, "hw_irq"].mean()) if hid_mask.sum() > 0 else 1.0
    mem_vol_total = float(kernel_df["mem_read_bytes"].sum())

    print(
        f"[GATE-INFO] Events={len(kernel_df)} ({density_hz:.2f} Hz), "
        f"Lost={lost_events}, Mean_HW_IRQ={hw_irq_mean:.3f}, "
        f"Total_MemRead={mem_vol_total:.0f} B"
    )

    actions_df.to_parquet(actions_path, index=False)
    kernel_df.to_parquet(kernel_path, index=False)

    manifest = {
        "collector_version": COLLECTOR_VERSION,
        "git_commit": get_git_commit(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "os_platform": platform.platform(),
        "kernel_release": platform.release(),
        "session_id": args.session_id,
        "mode": args.mode,
        "workload": args.workload,
        "workload_semantic": _workload_semantic(os_tag, args.workload),
        "duration_sec": args.duration,
        "target_binary": target_bin,
        "artifacts": {
            "actions_file": actions_path.name,
            "actions_sha256": sha256_file(actions_path),
            "kernel_file": kernel_path.name,
            "kernel_sha256": sha256_file(kernel_path),
        },
        "gate_diagnostics": {
            "kernel_event_count": int(len(kernel_df)),
            "action_event_count": int(len(actions_df)),
            "kernel_density_hz": round(density_hz, 3),
            "lost_events": int(lost_events),
            "mean_hw_irq": round(hw_irq_mean, 4),
            "total_mem_read_bytes": round(mem_vol_total, 2),
        },
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved -> {manifest_path}")


if __name__ == "__main__":
    main()
