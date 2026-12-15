"""Offline checks for RescuePlanner on synthetic occupancy grids.

Run:  python tmp/test_rescue_planner.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from app.rescue_planner import RescuePlanner


def build_room(gap: tuple[float, float] | None,
               full_width: bool = False) -> tuple[list[float], RescuePlanner]:
    """Room with a wall at y=3.0 m; ``gap`` frees an x-interval in the wall.

    ``full_width`` spans the whole field of view so no route can go around the
    wall ends — the only way to make the goal truly unreachable.
    """
    planner = RescuePlanner(98, 50, 0.1, 4.85)
    occupancy = [0.0] * (planner.width * planner.height)
    wall_row, _ = planner.to_cell(0.0, 3.0)
    columns = range(planner.width) if full_width else [
        planner.to_cell(x, 3.0)[1] for x in
        (-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    ]
    for col in columns:
        occupancy[wall_row * planner.width + col] = 1.0
    if gap is not None:
        for col in columns:
            x, _ = planner.to_metres(wall_row, col)
            if gap[0] <= x <= gap[1]:
                occupancy[wall_row * planner.width + col] = 0.0
    return occupancy, planner


def main() -> None:
    # 1) Gap off to the right: the route must detour through it.
    occupancy, planner = build_room(gap=(1.4, 1.9))
    plan = planner.plan(occupancy, start_xy=(0.0, 0.5), goal_xy=(0.0, 4.0))
    assert plan.reachable, "route through the gap must exist"
    direct = abs(4.0 - 0.5)
    assert plan.length_m >= direct, "detour cannot be shorter than straight line"
    assert plan.length_m < direct * 2.2, f"suspiciously long detour: {plan.length_m:.2f} m"
    gap_crossings = [p for p in plan.path if abs(p[1] - 3.0) < 0.15]
    assert gap_crossings, "path must cross the wall plane (through the gap)"
    assert all(1.2 <= p[0] <= 2.1 for p in gap_crossings), \
        f"crossed the wall outside the gap: {gap_crossings}"

    # 2) Solid full-width wall: no route, honest unreachable report.
    solid, planner2 = build_room(gap=None, full_width=True)
    blocked_plan = planner2.plan(solid, start_xy=(0.0, 0.5), goal_xy=(0.0, 4.0))
    assert not blocked_plan.reachable, "solid wall must block the route"

    # 3) Empty room: near-straight route, ETA sane.
    empty = [0.0] * (planner.width * planner.height)
    straight = planner.plan(empty, start_xy=(0.0, 0.5), goal_xy=(0.0, 4.0))
    assert straight.reachable
    assert abs(straight.length_m - direct) < 0.3, straight.length_m
    assert abs(straight.eta_s - straight.length_m / 1.2) < 0.01

    # 4) Goal inside furniture: snapped to a free cell, still reachable.
    occupied_room = [0.0] * (planner.width * planner.height)
    row, col = planner.to_cell(0.0, 4.0)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            occupied_room[(row + dr) * planner.width + (col + dc)] = 1.0
    snapped = planner.plan(occupied_room, start_xy=(0.0, 0.5), goal_xy=(0.0, 4.0))
    assert snapped.reachable, "goal inside furniture should snap to a free cell"

    # 5) Start point off-grid is clamped, not crashed.
    clamped = planner.plan(empty, start_xy=(0.0, -1.0), goal_xy=(0.0, 4.0))
    assert clamped.reachable

    print(f"OK: gap detour {plan.length_m:.2f} m (direct {direct:.2f} m), "
          f"solid wall blocked, empty room {straight.length_m:.2f} m, "
          f"snap/clamp reachable={snapped.reachable}/{clamped.reachable}")


if __name__ == "__main__":
    main()
