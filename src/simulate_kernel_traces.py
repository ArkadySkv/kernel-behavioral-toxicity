"""
Synthetic kernel trace generator (v2.2, matches real data structure).

Four bot regimes matching data/raw/:
  - bot_mem:            reads external memory, scripted timing
  - bot_uinput:         zero memory, injects via /dev/uinput or SendInput
  - bot_stealth_jitter: zero memory, Gaussian timing (sigma=145ms)
  - bot_throttled_burst: zero memory, burst (5x150ms) + cooldown (1x2000ms)

Human baseline: log-normal timing, physical IRQ (94%), no memory reads.
"""
import numpy as np
import pandas as pd
from typing import Tuple

BOT_REGIMES = ["bot_mem", "bot_uinput", "bot_stealth_jitter", "bot_throttled_burst"]


def generate_dataset(
    n_sessions: int = 40,
    events_per_session: int = 800,
    bot_fraction: float = 0.30,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (game_actions, kernel_events) with `regime` column on game_actions.
    Each session assigned to exactly one regime (human or one of 4 bots).
    """
    rng = np.random.default_rng(seed)
    game_rows, kernel_rows = [], []
    current_time_ms = 1_700_000_000_000.0

    n_bot = int(n_sessions * bot_fraction)
    n_hum = n_sessions - n_bot
    regimes = ["human"] * n_hum + [BOT_REGIMES[i % len(BOT_REGIMES)] for i in range(n_bot)]
    rng.shuffle(regimes)

    for session_id, regime in enumerate(regimes):
        is_human = regime == "human"
        base_latency_ms = rng.uniform(15.0, 95.0)

        for step in range(events_per_session):
            # --- Timing per regime ---
            if is_human:
                dt_ms = rng.lognormal(mean=6.6, sigma=0.55)
            elif regime == "bot_mem":
                dt_ms = rng.normal(loc=650.0, scale=35.0)
            elif regime == "bot_uinput":
                dt_ms = rng.normal(loc=650.0, scale=35.0)
            elif regime == "bot_stealth_jitter":
                dt_ms = rng.normal(loc=650.0, scale=145.0)
            elif regime == "bot_throttled_burst":
                if step % 6 < 5:
                    dt_ms = rng.normal(loc=150.0, scale=20.0)
                else:
                    dt_ms = rng.normal(loc=2000.0, scale=200.0)
            else:
                dt_ms = rng.normal(loc=650.0, scale=35.0)
            dt_ms = max(120.0, dt_ms)
            current_time_ms += dt_ms

            is_toxic = int((not is_human) and (rng.random() < 0.75))

            game_rows.append({
                "session_id": session_id,
                "action_ts_ms": current_time_ms,
                "action_type": int(rng.integers(0, 4)),
                "net_jitter_ms": abs(rng.normal(base_latency_ms, 8.0)),
                "is_toxic": is_toxic,
                "regime": regime,
            })

            # --- Kernel events per regime ---
            for _ in range(int(rng.integers(3, 8))):
                k_ts = current_time_ms + rng.uniform(-180.0, -2.0)

                if is_human:
                    hw_irq = int(rng.random() < 0.94)
                    mem = float(rng.exponential(256.0))
                    sq = float(rng.integers(1, 6))
                elif regime == "bot_mem":
                    hw_irq = int(rng.random() < 0.15)
                    mem = float(rng.exponential(4096.0))   # external memory reads
                    sq = float(rng.integers(4, 15))
                elif regime in ("bot_uinput", "bot_stealth_jitter", "bot_throttled_burst"):
                    hw_irq = 0                              # synthetic HID
                    mem = 0.0                               # zero cross-process memory
                    sq = float(rng.integers(4, 15))
                else:
                    hw_irq = int(rng.random() < 0.15)
                    mem = float(rng.exponential(4096.0))
                    sq = float(rng.integers(4, 15))

                kernel_rows.append({
                    "session_id": session_id,
                    "kernel_ts_ms": k_ts,
                    "hw_irq": hw_irq,
                    "mem_read_bytes": mem,
                    "sched_queue_depth": sq,
                })

    return pd.DataFrame(game_rows), pd.DataFrame(kernel_rows)


def generate_dataset_custom(
    n_sessions: int = 60, events_per_session: int = 800,
    bot_fraction: float = 0.30, seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible alias for adversarial_audit_v2.py."""
    return generate_dataset(n_sessions, events_per_session, bot_fraction, seed)
