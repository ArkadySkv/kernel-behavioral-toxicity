#!/usr/bin/env python3
"""
Unified OS Kernel Telemetry & Action Stream Recorder (v3.0.0-paper1).
Supports 5 ground-truth regimes:
  - human               : Real physical HID/evdev input
  - bot_mem             : External memory-reading bot (ReadProcessMemory / process_vm_readv)
  - bot_uinput          : Zero-memory-read virtual HID injector
  - bot_stealth_jitter  : Zero-memory-read humanized timer bot
  - bot_throttled_burst : Zero-memory-read rate-limited burst bot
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

# Linux: bcc lives in system dist-packages; venv site-packages already on path.
if sys.platform.startswith("linux"):
    sys.path.append("/home/arkasha/Documents/virtenv/lib/python3.12/site-packages")
    sys.path.append("/usr/lib/python3/dist-packages")

import numpy as np
import pandas as pd

COLLECTOR_VERSION = "3.0.0-paper1"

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

TRACEPOINT_PROBE(syscalls, sys_enter_write) {
    u32 _fd_idx = 0;
    u32 *_fd = target_uinput_fd.lookup(&_fd_idx);
    if (_fd && *_fd != 0 && args->fd == *_fd) {
        u32 _tp_idx = 0;
        u32 *_tp = target_pid_hid.lookup(&_tp_idx);
        u32 current_pid = bpf_get_current_pid_tgid() >> 32;
        if (_tp && *_tp != 0 && current_pid == *_tp) {
            struct event_t evt = {};
            evt.ts_ns = bpf_ktime_get_ns();
            evt.pid = current_pid;
            evt.hw_irq = 0;
            evt.mem_read_bytes = 0;
            evt.sched_queue = 7;
            events.perf_submit(args, &evt, sizeof(evt));
        }
    }
    return 0;
}

int kprobe__input_pass_values(struct pt_regs *ctx, void *handle, void *vals, unsigned int count) {
    if (count == 0) return 0;
    struct event_t evt = {};
    evt.ts_ns = bpf_ktime_get_ns();
    evt.pid = bpf_get_current_pid_tgid() >> 32;
    evt.mem_read_bytes = 0;
    evt.sched_queue = 1;
    u32 _tp_idx = 0;
    u32 *_tp = target_pid_hid.lookup(&_tp_idx);
    if (_tp && *_tp != 0) return 0;
    evt.hw_irq = 1;
    events.perf_submit(ctx, &evt, sizeof(evt));
    return 0;
}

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


# ============================================================
# Windows helpers
# ============================================================

def _classify_windows_etw_event(provider, event_id, task, opcode, details):
    import re as _re
    p = (provider or "").strip()
    ud = (details or "").lower()

    hw_irq = 1
    mem_read_bytes = 0.0
    sched_queue_depth = 2.0
    semantic = "other"

    if "Win32k" in p:
        hw_irq = 1
        sched_queue_depth = 1.0
        semantic = "input_event"
    elif "Kernel-Process" in p:
        eid = int(event_id or 0)
        if eid in (1, 3):
            sched_queue_depth = 3.0
            semantic = "process_start" if eid == 1 else "thread_start"
        elif eid in (2, 4):
            sched_queue_depth = 2.0
            semantic = "process_stop" if eid == 2 else "thread_stop"
        elif eid == 5:
            sched_queue_depth = 2.0
            semantic = "image_load"
        else:
            sched_queue_depth = 2.0
            semantic = "process_other"
    elif "Kernel-File" in p:
        sched_queue_depth = 2.0
        semantic = "file_io"
    elif "Kernel-Registry" in p:
        sched_queue_depth = 2.0
        semantic = "registry"
    elif "Kernel-Network" in p:
        sched_queue_depth = 2.0
        semantic = "network"
    elif "Sysmon" in p:
        eid = int(event_id or 0)
        if eid == 10:
            sched_queue_depth = 4.0
            semantic = "mem_read"
            mem_read_bytes = 4096.0
        else:
            sched_queue_depth = 2.0
            semantic = "sysmon_other"
    elif "Kernel-Audit-API-Calls" in p:
        sched_queue_depth = 4.0
        semantic = "audit_api"
        if _re.search(r"readprocessmemory|readvm", ud):
            sched_queue_depth = 4.0
            semantic = "mem_read"
        elif _re.search(r"writeprocessmemory|writevm", ud):
            sched_queue_depth = 5.0
            semantic = "mem_write"
        elif _re.search(r"createremotethread|setthreadcontext|queueuserapc", ud):
            sched_queue_depth = 5.0
            semantic = "code_injection"
        if semantic in ("mem_read", "mem_write"):
            m = _re.search(r"(?:size|length|bytes?)[=: ](\d+)", ud)
            if m:
                try:
                    n = int(m.group(1))
                    if 0 < n < 100_000_000:
                        mem_read_bytes = float(n)
                except ValueError:
                    pass
            if mem_read_bytes == 0.0:
                mem_read_bytes = 4096.0

    return {
        "hw_irq": hw_irq,
        "mem_read_bytes": mem_read_bytes,
        "sched_queue_depth": sched_queue_depth,
        "semantic": semantic,
    }


def _find_mem_read_victim(k32):
    """Find a live cross-process victim (notepad/calc/mspaint)."""
    try:
        class _PE32(ctypes.Structure):
            _fields_ = [
                ("dwSize", ctypes.c_ulong),
                ("cntUsage", ctypes.c_ulong),
                ("th32ProcessID", ctypes.c_ulong),
                ("th32DefaultHeapID", ctypes.c_void_p),
                ("th32ModuleID", ctypes.c_ulong),
                ("cntThreads", ctypes.c_ulong),
                ("th32ParentProcessID", ctypes.c_ulong),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", ctypes.c_ulong),
                ("szExeFile", ctypes.c_char * 260),
            ]
        # CRITICAL for Win64: set argtypes/restype on ALL k32 calls
        k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        k32.Process32First.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PE32)]
        k32.Process32First.restype = ctypes.c_int
        k32.Process32Next.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PE32)]
        k32.Process32Next.restype = ctypes.c_int
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        snap = k32.CreateToolhelp32Snapshot(0x2, 0)
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
        if not snap or snap == INVALID_HANDLE_VALUE:
            return 0

        pe = _PE32()
        pe.dwSize = ctypes.sizeof(_PE32)
        if k32.Process32First(snap, ctypes.byref(pe)):
            while True:
                nm = pe.szExeFile.decode("ascii", "ignore").lower()
                if nm in ("notepad.exe", "calc.exe", "mspaint.exe"):
                    k32.CloseHandle(snap)
                    return int(pe.th32ProcessID) & 0xFFFFFFFF
                if not k32.Process32Next(snap, ctypes.byref(pe)):
                    break
        k32.CloseHandle(snap)
    except Exception as e:
        print(f"[VICTIM] error: {e}", file=sys.stderr)
    return 0




def _enable_ntapi_audit():
    try:
        k32 = ctypes.windll.kernel32
        class _AP(ctypes.Structure):
            _fields_ = [("Flags", ctypes.c_uint32)]
        k32.SetProcessMitigationPolicy.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
        ]
        k32.SetProcessMitigationPolicy.restype = ctypes.c_int
        p = _AP()
        p.Flags = 0x03
        ok = k32.SetProcessMitigationPolicy(18, ctypes.byref(p), ctypes.sizeof(p))
        print(f"[AUDIT] SetProcessMitigationPolicy -> {bool(ok)}", file=sys.stderr)
        return bool(ok)
    except Exception as e:
        print(f"[AUDIT] error: {e}", file=sys.stderr)
        return False




def _poll_cross_process_handles(session_id, duration_sec, callback, poll_hz=10, target_pid=None):
    import ctypes as _ct

    ntapi = _ct.windll.ntdll
    ntapi.NtQuerySystemInformation.argtypes = [
        _ct.c_int, _ct.c_void_p, _ct.c_ulong, _ct.POINTER(_ct.c_ulong)
    ]
    ntapi.NtQuerySystemInformation.restype = _ct.c_long
    SystemExtendedHandleInformation = 64
    PROCESS_VM_READ = 0x0010
    PROCESS_QUERY_INFORMATION = 0x0400
    OBJECT_TYPE_PROCESS = 7

    class SHANDLE(_ct.Structure):
        _fields_ = [
            ("Object", _ct.c_void_p),
            ("UniqueProcessId", _ct.c_void_p),
            ("HandleValue", _ct.c_void_p),
            ("GrantedAccess", _ct.c_ulong),
            ("CreatorBackTraceIndex", _ct.c_ushort),
            ("ObjectTypeIndex", _ct.c_ushort),
            ("HandleAttributes", _ct.c_ulong),
            ("Reserved", _ct.c_ulong),
        ]

    buf = _ct.create_string_buffer(16 * 1024 * 1024)
    ret_len = _ct.c_ulong(0)
    interval = 1.0 / max(1, poll_hz)
    end_ts = time.time() + duration_sec

    while time.time() < end_ts:
        status = ntapi.NtQuerySystemInformation(
            SystemExtendedHandleInformation, buf, len(buf), _ct.byref(ret_len)
        )
        if status != 0:
            time.sleep(0.5)
            continue
        n = _ct.cast(buf, _ct.POINTER(_ct.c_void_p)).contents.value or 0
        if n <= 0 or n > 10_000_000:
            time.sleep(0.5)
            continue
        arr_addr = _ct.addressof(buf) + 16
        arr = _ct.cast(arr_addr, _ct.POINTER(SHANDLE * n)).contents
        for i in range(n):
            h = arr[i]
            ga = h.GrantedAccess & 0xFFFFFFFF
            if h.ObjectTypeIndex != OBJECT_TYPE_PROCESS:
                continue
            if not (ga & PROCESS_VM_READ):
                continue
            if not (ga & PROCESS_QUERY_INFORMATION):
                continue
            owner = int(h.UniqueProcessId or 0)
            if owner == 0:
                continue
            if target_pid and owner != target_pid:
                continue
            hval = int(h.HandleValue or 0)
            callback({
                "timestamp": time.time() * 1000.0,
                "event_id": 0,
                "pid": owner,
                "provider": "NtQuerySystemInformation:Handle",
                "opcode": 0,
                "task": 0,
                "process_name": None,
                "image_path": None,
                "details": f"GrantedAccess=0x{ga:08x} handle=0x{hval:x}",
                "hw_irq": 1,
                "mem_read_bytes": 4096.0,
                "sched_queue_depth": 4.0,
                "semantic": "mem_read",
                "session_id": int(session_id),
            })
        time.sleep(interval)


# ============================================================
# ActionStreamRecorder
# ============================================================

class ActionStreamRecorder:
    def __init__(self, session_id: int, mode: str, duration_sec: int, seed: int = 42):
        self.session_id = session_id
        self.mode = mode
        self.duration_sec = duration_sec
        self.rng = np.random.default_rng(seed + session_id)
        self.rows: List[Dict] = []
        self._stop = threading.Event()
        self._uinput_fd = None
        self._victim_handle = None
        self._cooperative_audit = False
        self._audit_enabled = False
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
            fcntl.ioctl(fd, UI_SET_EVBIT, 0x02)
            fcntl.ioctl(fd, UI_SET_RELBIT, 0x00)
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
                fcntl.ioctl(self._uinput_fd, 0x5502)
                os.close(self._uinput_fd)
            except Exception:
                pass
            self._uinput_fd = None
        if getattr(self, "_victim_handle", None):
            try:
                ctypes.windll.kernel32.CloseHandle(self._victim_handle)
            except Exception:
                pass
            self._victim_handle = None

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
                if self._cooperative_audit and not self._audit_enabled:
                    _enable_ntapi_audit()
                    self._audit_enabled = True
                # CRITICAL: set argtypes/restype for 64-bit correctness
                k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
                k32.OpenProcess.restype = ctypes.c_void_p
                k32.ReadProcessMemory.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
                ]
                k32.ReadProcessMemory.restype = ctypes.c_int
                k32.CloseHandle.argtypes = [ctypes.c_void_p]
                k32.CloseHandle.restype = ctypes.c_int

                if self._victim_handle is None:
                    pid = _find_mem_read_victim(k32) or os.getpid()
                    self._victim_handle = k32.OpenProcess(0x0410, False, pid & 0xFFFFFFFF)
                    print(f"[MEM] victim_handle opened (pid={pid})", file=sys.stderr)
                if self._victim_handle:
                    buf = ctypes.create_string_buffer(4096)
                    rd = ctypes.c_size_t(0)
                    k32.ReadProcessMemory(
                        self._victim_handle, ctypes.addressof(buf), buf, 4096, ctypes.byref(rd)
                    )
            except Exception as e:
                print(f"[MEM] exception: {e}", file=sys.stderr)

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
            if sys.platform == "win32":
                now_ms = time.time() * 1000.0  # Unix ms (matches ETW after FILETIME->Unix)
            else:
                now_ms = monotonic_ms()        # monotonic ms (matches Linux bpf_ktime offset)
            self.rows.append({
                "session_id": self.session_id,
                "action_ts_ms": now_ms,
                "action_type": int(self.rng.integers(0, 4)),
                "net_jitter_ms": abs(float(self.rng.normal(base_latency, 7.5))),
                "is_toxic": is_toxic,
                "regime": self.mode,
            })


# ============================================================
# Linux collector
# ============================================================

def collect_linux_kernel(
    session_id: int, duration_sec: int, target_pid: int = 0, uinput_fd: int = 0,
) -> Tuple[pd.DataFrame, int]:
    from bcc import BPF

    b = BPF(text=BPF_PROGRAM)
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

    def handle_event(cpu, data, size):
        nonlocal t_bpf_offset
        evt = b["events"].event(data)
        evt_ms = evt.ts_ns / 1e6
        if t_bpf_offset is None:
            t_bpf_offset = monotonic_ms() - evt_ms
        rows.append({
            "session_id": session_id,
            "kernel_ts_ms": evt_ms + t_bpf_offset,
            "hw_irq": int(evt.hw_irq),
            "mem_read_bytes": float(evt.mem_read_bytes),
            "sched_queue_depth": float(evt.sched_queue),
        })

    def handle_lost(lost_cnt):
        nonlocal lost_events
        lost_events += int(lost_cnt)
        print(f"[LOUD-WARN][eBPF] Perf buffer dropped {lost_cnt} events!", file=sys.stderr)

    b["events"].open_perf_buffer(handle_event, lost_cb=handle_lost, page_cnt=128)
    end_ms = t_py_start + (duration_sec * 1000.0)
    while monotonic_ms() < end_ms:
        b.perf_buffer_poll(timeout=50)

    return pd.DataFrame(rows), lost_events


# ============================================================
# Windows collector
# ============================================================

def collect_windows_kernel(session_id: int, duration_sec: int,
                           cooperative_audit: bool = False,
                           target_pid: int = None) -> Tuple[pd.DataFrame, int]:
    import csv
    import tempfile as _tf

    # v3.0.1: Win32k disabled (90%+ noise on active desktop).
    # Audit-API-Calls disabled (requires caller cooperation, not adversarial-realistic).
    # Sysmon Event ID 10 = cross-process handle audit (production-grade, non-cooperative).
    providers = [
        "{22FB2CD6-0E7B-422B-A0C7-2FAD1FD0E716}",  # Kernel-Process
        "{EDD08927-9CC4-4E65-B970-C2560FB5C289}",  # Kernel-File
        "{70EB4F03-C1DE-4F73-A051-33D13D5413BD}",  # Kernel-Registry
        "{7DD42A49-5329-4832-8DFD-43D979153A88}",  # Kernel-Network
        # Sysmon removed: filter unreliable (kept 0 / dropped N). Handle poll covers cross-process.
    ]
    keywords = "0xFFFFFFFFFFFFFFFF"
    level = "5"

    session = f"KBT_Session_{session_id}"
    tmpdir = _tf.mkdtemp(prefix="kbt_etw_")
    pf_path = os.path.join(tmpdir, "providers.txt")
    etl_path = os.path.join(tmpdir, f"{session}.etl")
    csv_path = os.path.join(tmpdir, f"{session}.csv")

    with open(pf_path, "w", encoding="ascii") as fh:
        for guid in providers:
            fh.write(f"{guid} {keywords} {level}\n")

    empty_cols = [
        "session_id", "timestamp", "event_id", "pid", "provider", "opcode", "task",
        "process_name", "image_path", "details",
        "hw_irq", "mem_read_bytes", "sched_queue_depth", "semantic",
    ]

    def _run(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, shell=False)

    _run(["logman", "stop", session, "-ets"])
    _run(["logman", "delete", session, "-ets"])

    r = _run(["logman", "create", "trace", session, "-pf", pf_path, "-o", etl_path, "-ets"])
    if r.returncode != 0:
        print(f"[WARN] logman create failed: {r.stderr.strip()}")
        return pd.DataFrame(columns=empty_cols), 0

    _handle_events = []
    _poll_thread = threading.Thread(
        target=_poll_cross_process_handles,
        args=(session_id, duration_sec, _handle_events.append),
        kwargs={"target_pid": target_pid},
        daemon=True,
    )
    _poll_thread.start()

    try:
        time.sleep(duration_sec)
    except KeyboardInterrupt:
        print("\n[!] Collection interrupted - saving partial data...")
    finally:
        _run(["logman", "stop", session, "-ets"])
        _run(["logman", "delete", session, "-ets"])
        _poll_thread.join(timeout=2.0)

    r = _run(["tracerpt", etl_path, "-o", csv_path, "-of", "CSV", "-y"])
    if r.returncode != 0 or not os.path.exists(csv_path):
        print(f"[WARN] tracerpt failed: {r.stderr.strip()}")
        kernel_df = pd.DataFrame(columns=empty_cols)
    else:
        fixed_names = [
            "Event Name", "Type", "Event ID", "Version", "Channel",
            "Level", "Opcode", "Task", "Keyword", "PID", "TID",
            "Processor Number", "Instance ID", "Parent Instance ID",
            "Activity ID", "Related Activity ID", "Clock-Time",
            "Kernel(ms)", "User(ms)",
        ]
        fixed_n = len(fixed_names)
        all_names = fixed_names + ["User Data"]
        rows = []
        try:
            with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.reader(fh)
                next(reader)
                for row in reader:
                    if len(row) < fixed_n:
                        continue
                    rows.append(row[:fixed_n] + [" | ".join(row[fixed_n:])])
        except Exception as exc:
            print(f"[WARN] csv parse failed: {exc}")
            rows = []

        if not rows:
            kernel_df = pd.DataFrame(columns=empty_cols)
        else:
            kernel_df = pd.DataFrame(rows, columns=all_names).rename(columns={
                "Event Name": "provider", "Event ID": "event_id", "PID": "pid",
                "Opcode": "opcode", "Task": "task", "Clock-Time": "timestamp",
                "User Data": "details",
            })
            kernel_df["process_name"] = None
            kernel_df["image_path"] = None
            kernel_df["timestamp"] = pd.to_numeric(kernel_df["timestamp"], errors="coerce")
            # ETW Clock-Time = FILETIME (100ns ticks since 1601-01-01).
            # Convert to Unix ms (since 1970-01-01) to match action_ts_ms (Unix ms).
            # FILETIME_epoch_offset_ms = 11644473600000 (= 116444736000000000 // 10000)
            kernel_df["timestamp"] = kernel_df["timestamp"] / 10000.0 - 11644473600000.0
            # NOTE: do NOT add kernel_ts_ms here. run_benchmark.py load synthesizes
            # kernel_ts_ms = timestamp for ALL rows (ETW + handle poll) after fix.
            kernel_df["event_id"] = pd.to_numeric(kernel_df["event_id"], errors="coerce")
            kernel_df["pid"] = pd.to_numeric(kernel_df["pid"], errors="coerce")
            kernel_df = kernel_df.dropna(subset=["timestamp"]).reset_index(drop=True)
            kernel_df["hw_irq"] = 1
            kernel_df["mem_read_bytes"] = 0.0
            kernel_df["sched_queue_depth"] = 2.0
            kernel_df["semantic"] = "other"
            if not kernel_df.empty:
                enriched = kernel_df.apply(
                    lambda row: _classify_windows_etw_event(
                        row.get("provider"), row.get("event_id"),
                        row.get("task"), row.get("opcode"), row.get("details"),
                    ),
                    axis=1, result_type="expand",
                )
                kernel_df["hw_irq"] = enriched["hw_irq"].values
                kernel_df["mem_read_bytes"] = enriched["mem_read_bytes"].values
                kernel_df["sched_queue_depth"] = enriched["sched_queue_depth"].values
                kernel_df["semantic"] = enriched["semantic"].values

    if _handle_events:
        _extra = pd.DataFrame(_handle_events)
        kernel_df = pd.concat([kernel_df, _extra], ignore_index=True)
        print(f"[HANDLE-POLL] merged {len(_handle_events)} cross-process handle events")

    # Filter Sysmon noise: keep only events with source PID == our collector
    if not kernel_df.empty and "provider" in kernel_df.columns:
        # Drop ALL Sysmon Event ID 10 except our own PID (cross-process handle audit).
        # Sysmon 10 fires for every OpenProcess system-wide  huge noise.
        sysmon_mask = kernel_df["provider"].astype(str).str.contains("Sysmon", na=False)
        sysmon_eid = pd.to_numeric(kernel_df["event_id"], errors="coerce") == 10
        sysmon10 = sysmon_mask & sysmon_eid
        if sysmon10.any():
            our_pid = os.getpid()
            our_sysmon10 = sysmon10 & (pd.to_numeric(kernel_df["pid"], errors="coerce") == our_pid)
            n_dropped = int((sysmon10 & ~our_sysmon10).sum())
            print(f"[SYSMON] kept {int(our_sysmon10.sum())} / dropped {n_dropped} Event ID 10")
            keep = (~sysmon10) | our_sysmon10
            kernel_df = kernel_df[keep].reset_index(drop=True)

    # Coerce types for parquet
    for _col in ("session_id", "opcode", "task", "event_id", "pid"):
        if _col in kernel_df.columns:
            kernel_df[_col] = pd.to_numeric(kernel_df[_col], errors="coerce").fillna(0).astype("int64")
    for _col in ("hw_irq", "mem_read_bytes", "sched_queue_depth"):
        if _col in kernel_df.columns:
            kernel_df[_col] = pd.to_numeric(kernel_df[_col], errors="coerce").fillna(0.0).astype("float64")

    # Drop ETW metadata rows (Clock-Time=0 -> -11644473600000 after FILETIME->Unix).
    # These are EventTrace Header / PartitionInfoExtensionV2, not real kernel events.
    if "timestamp" in kernel_df.columns:
        _n_before = len(kernel_df)
        kernel_df = kernel_df[kernel_df["timestamp"] > 0].reset_index(drop=True)  # >0: drops Clock-Time=0 (-1.16e13)
        _n_dropped = _n_before - len(kernel_df)
        if _n_dropped:
            print(f"[CLOCK] Dropped {_n_dropped} metadata rows (Clock-Time=0)")

    if "session_id" not in kernel_df.columns:
        kernel_df.insert(0, "session_id", int(session_id))
    else:
        kernel_df["session_id"] = int(session_id)

    _out = [c for c in empty_cols if c in kernel_df.columns]
    return kernel_df[_out], 0


# ============================================================
# main
# ============================================================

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
        choices=["human", "bot_mem", "bot_uinput", "bot_stealth_jitter", "bot_throttled_burst"],
        required=True,
    )
    parser.add_argument("--workload", default="desktop")
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--target-binary", default="")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--cooperative-audit", action="store_true",
        help="Enable NtApiAudit on the bot process (validation only).",
    )
    parser.add_argument(
        "--target-pid", type=int, default=None,
        help="PID to scope kernel probes (default: system-wide on Linux, self on Windows).",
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
            raise FileExistsError(f"[GATE-FAIL][L4] Refusing overwrite of {p}.")

    default_bin = "/usr/bin/python3" if sys.platform.startswith("linux") else r"C:\Windows\System32\cmd.exe"
    target_bin = args.target_binary if args.target_binary else default_bin

    print(f"[START] session={args.session_id} os={os_tag} mode={args.mode} "
          f"workload={args.workload} dur={args.duration}s")

    recorder = ActionStreamRecorder(args.session_id, args.mode, args.duration)
    recorder._cooperative_audit = getattr(args, "cooperative_audit", False)
    t = threading.Thread(target=recorder.run, daemon=True)
    t.start()

    if sys.platform.startswith("linux"):
        if args.target_pid is not None:
            tpid = args.target_pid
        elif args.mode == "human":
            tpid = 0
        else:
            tpid = os.getpid()
        uinput_fd = recorder._uinput_fd if recorder._uinput_fd is not None else 0
        kernel_df, lost_events = collect_linux_kernel(
            args.session_id, args.duration, target_pid=tpid, uinput_fd=uinput_fd,
        )
    else:
        kernel_df, lost_events = collect_windows_kernel(
            args.session_id, args.duration,
            cooperative_audit=getattr(args, "cooperative_audit", False),
            target_pid=os.getpid(),
        )

    recorder.stop()
    t.join(timeout=2.0)

    actions_df = pd.DataFrame(recorder.rows)

    if actions_df.empty or kernel_df.empty:
        print(f"[WARN][L7] Empty stream: action_empty={actions_df.empty}, kernel_empty={kernel_df.empty}")

    density_hz = len(kernel_df) / max(1, args.duration)
    if "sched_queue_depth" not in kernel_df.columns:
        kernel_df["sched_queue_depth"] = float("nan")
    if "hw_irq" not in kernel_df.columns:
        kernel_df["hw_irq"] = 1.0
    if "mem_read_bytes" not in kernel_df.columns:
        kernel_df["mem_read_bytes"] = 0.0

    hid_mask = (kernel_df["sched_queue_depth"] == 1.0) | (kernel_df["sched_queue_depth"] == 7.0)
    uinput_mask = kernel_df["sched_queue_depth"] == 7.0
    print(f"[DEBUG] uinput_events={uinput_mask.sum()}, total_hid_events={hid_mask.sum()}")
    hw_irq_mean = float(kernel_df.loc[hid_mask, "hw_irq"].mean()) if hid_mask.sum() > 0 else 1.0
    mem_vol_total = float(kernel_df["mem_read_bytes"].sum())

    print(f"[GATE-INFO] Events={len(kernel_df)} ({density_hz:.2f} Hz), "
          f"Lost={lost_events}, Mean_HW_IRQ={hw_irq_mean:.3f}, Total_MemRead={mem_vol_total:.0f} B")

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