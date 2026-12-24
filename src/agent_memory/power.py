"""Power and user-idle state probes for Windows hosts."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass


@dataclass(frozen=True)
class PowerState:
    """Snapshot of power supply, battery, and interactive-user idle state."""

    on_ac: bool | None
    battery_percent: int | None
    idle_seconds: float | None
    session_interactive: bool
    error: str | None = None


def compute_idle_ms(tick_count: int, last_input_tick: int) -> int:
    """Compute unsigned DWORD elapsed milliseconds across tick-counter wraparound."""
    return (tick_count - last_input_tick) & 0xFFFFFFFF


def get_power_state() -> PowerState:
    """Read Windows AC/battery state and, independently, interactive idle time."""
    errors: list[str] = []
    on_ac: bool | None = None
    battery_percent: int | None = None

    class _SystemPowerStatus(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_ubyte),
            ("BatteryFlag", ctypes.c_ubyte),
            ("BatteryLifePercent", ctypes.c_ubyte),
            ("SystemStatusFlag", ctypes.c_ubyte),
            ("BatteryLifeTime", ctypes.c_uint32),
            ("BatteryFullLifeTime", ctypes.c_uint32),
        ]

    try:
        status = _SystemPowerStatus()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            errors.append("GetSystemPowerStatus failed")
        else:
            on_ac = {0: False, 1: True}.get(int(status.ACLineStatus))
            battery_percent = None if status.BatteryLifePercent == 255 else int(status.BatteryLifePercent)
    except Exception as exc:
        errors.append(f"power status unavailable: {type(exc).__name__}")

    session_interactive = False
    idle_seconds: float | None = None
    try:
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        session_id = ctypes.c_uint32()
        process_id = kernel32.GetCurrentProcessId()
        if not kernel32.ProcessIdToSessionId(process_id, ctypes.byref(session_id)):
            raise OSError("ProcessIdToSessionId failed")
        if int(session_id.value) == 0:
            raise OSError("non-interactive Session 0")

        class _LastInputInfo(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint32), ("dwTime", ctypes.c_uint32)]

        info = _LastInputInfo()
        info.cbSize = ctypes.sizeof(_LastInputInfo)
        if not user32.GetLastInputInfo(ctypes.byref(info)):
            raise OSError("GetLastInputInfo failed")
        tick_count = int(kernel32.GetTickCount()) & 0xFFFFFFFF
        idle_seconds = compute_idle_ms(tick_count, int(info.dwTime)) / 1000.0
        session_interactive = True
    except Exception as exc:
        errors.append(f"idle state unavailable: {exc}")

    return PowerState(
        on_ac=on_ac,
        battery_percent=battery_percent,
        idle_seconds=idle_seconds,
        session_interactive=session_interactive,
        error="; ".join(errors) if errors else None,
    )
