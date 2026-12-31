"""Per-junction finite-state safety controller for conflict-free signal transitions.

Enforces:
    - Minimum green time (min_green = 10 s) for normal phases
    - Yellow transition (yellow_time = 3 s)
    - All-red clearance (all_red_time = 2 s)
    - NEVER jumps directly from conflicting green to green
    - Clean recovery to normal cycling after emergency release
"""

from __future__ import annotations

from dataclasses import dataclass

# Corridor TLS states (verified against generate_corridor.py output)
EW_GREEN = "rrrrGGGgrrrrGGGg"
EW_YELLOW = "rrrryyyyrrrryyyy"
NS_GREEN = "GGGgrrrrGGGgrrrr"
NS_YELLOW = "yyyyrrrryyyyrrrr"
ALL_RED = "rrrrrrrrrrrrrrrr"


@dataclass
class JunctionSafetyState:
    junction_id: str
    mode: str             # "NORMAL" | "PREEMPT_REQUESTED" | "EMERGENCY_PRIORITY" | "RECOVERY"
    phase_name: str       # "EW_GREEN" | "EW_YELLOW" | "ALL_RED" | "NS_GREEN" | "NS_YELLOW"
    signal_state: str
    elapsed_in_phase: int
    desired_phase: str    # "EW_GREEN" | "NS_GREEN"
    transitions_logged: list[tuple[int, str, str]]


class SafeJunctionController:
    """Safe 2-phase signal controller for a single corridor junction."""

    def __init__(
        self,
        junction_id: str,
        normal_green: int = 25,
        min_green: int = 10,
        yellow_time: int = 3,
        all_red_time: int = 2,
        initial_phase: str = "EW_GREEN",
    ) -> None:
        self.junction_id = junction_id
        self.normal_green = normal_green
        self.min_green = min_green
        self.yellow_time = yellow_time
        self.all_red_time = all_red_time

        self.phase_name = initial_phase
        self.signal_state = EW_GREEN if initial_phase == "EW_GREEN" else NS_GREEN
        self.elapsed = 0
        self.mode = "NORMAL"
        self.target_after_all_red = "NS_GREEN" if initial_phase == "EW_GREEN" else "EW_GREEN"
        self.priority_phase: str | None = None
        self.transition_history: list[tuple[int, str, str]] = []
        self.illegal_direct_switches = 0

    def _set_phase(self, sim_time: int, new_phase: str, new_state: str) -> None:
        # Safety invariant: never switch directly EW_GREEN <-> NS_GREEN
        if {self.phase_name, new_phase} == {"EW_GREEN", "NS_GREEN"}:
            self.illegal_direct_switches += 1
            raise RuntimeError(
                f"SAFETY VIOLATION at {self.junction_id}: attempted direct "
                f"{self.phase_name} -> {new_phase} without YELLOW/ALL_RED!"
            )
        if new_phase != self.phase_name:
            self.transition_history.append((sim_time, self.phase_name, new_phase))
        self.phase_name = new_phase
        self.signal_state = new_state
        self.elapsed = 0

    def request_priority(self, target_phase: str = "EW_GREEN") -> None:
        """Request emergency green phase (executed safely via YELLOW -> ALL_RED if needed)."""
        if target_phase not in ("EW_GREEN", "NS_GREEN"):
            raise ValueError(f"Invalid target phase: {target_phase}")
        self.priority_phase = target_phase
        if self.phase_name == target_phase:
            self.mode = "EMERGENCY_PRIORITY"
        else:
            self.mode = "PREEMPT_REQUESTED"

    def release_priority(self) -> None:
        """Cancel emergency priority and smoothly resume normal cycling."""
        if self.priority_phase is not None or self.mode != "NORMAL":
            self.priority_phase = None
            self.mode = "RECOVERY"

    def step(self, sim_time: int) -> str:
        """Advance signal safety FSM by 1 second and return the safe TLS state string."""
        self.elapsed += 1

        # Handle active emergency priority
        if self.priority_phase is not None:
            if self.phase_name == self.priority_phase:
                self.mode = "EMERGENCY_PRIORITY"
                return self.signal_state
            if self.phase_name in ("EW_GREEN", "NS_GREEN"):
                # Respect min_green before switching away from conflicting phase
                if self.elapsed >= self.min_green:
                    self.target_after_all_red = self.priority_phase
                    if self.phase_name == "EW_GREEN":
                        self._set_phase(sim_time, "EW_YELLOW", EW_YELLOW)
                    else:
                        self._set_phase(sim_time, "NS_YELLOW", NS_YELLOW)
                return self.signal_state
            if self.phase_name == "EW_YELLOW" and self.elapsed >= self.yellow_time:
                self._set_phase(sim_time, "ALL_RED", ALL_RED)
                return self.signal_state
            if self.phase_name == "NS_YELLOW" and self.elapsed >= self.yellow_time:
                self._set_phase(sim_time, "ALL_RED", ALL_RED)
                return self.signal_state
            if self.phase_name == "ALL_RED" and self.elapsed >= self.all_red_time:
                nxt = self.priority_phase
                self.mode = "EMERGENCY_PRIORITY"
                self._set_phase(sim_time, nxt, EW_GREEN if nxt == "EW_GREEN" else NS_GREEN)
                return self.signal_state
            return self.signal_state

        # Normal cycling / recovery back to normal
        if self.mode == "RECOVERY" and self.phase_name in ("EW_GREEN", "NS_GREEN"):
            if self.elapsed >= self.min_green:
                self.mode = "NORMAL"

        if self.phase_name == "EW_GREEN" and self.elapsed >= self.normal_green:
            self.target_after_all_red = "NS_GREEN"
            self._set_phase(sim_time, "EW_YELLOW", EW_YELLOW)
        elif self.phase_name == "NS_GREEN" and self.elapsed >= self.normal_green:
            self.target_after_all_red = "EW_GREEN"
            self._set_phase(sim_time, "NS_YELLOW", NS_YELLOW)
        elif self.phase_name in ("EW_YELLOW", "NS_YELLOW") and self.elapsed >= self.yellow_time:
            self._set_phase(sim_time, "ALL_RED", ALL_RED)
        elif self.phase_name == "ALL_RED" and self.elapsed >= self.all_red_time:
            nxt = self.target_after_all_red
            self.mode = "NORMAL"
            self._set_phase(sim_time, nxt, EW_GREEN if nxt == "EW_GREEN" else NS_GREEN)

        return self.signal_state

    def snapshot(self) -> dict[str, object]:
        return {
            "junction_id": self.junction_id,
            "mode": self.mode,
            "phase_name": self.phase_name,
            "signal_state": self.signal_state,
            "elapsed_s": self.elapsed,
            "priority_active": self.priority_phase is not None,
        }
