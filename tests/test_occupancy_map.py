"""Offline sanity check for SpaceMapper using synthetic point clouds.

Run:  python tmp/test_occupancy_map.py
No radar or serial hardware is required.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from app.occupancy_map import SpaceMapConfig, SpaceMapper


def wall_and_moving_person_points(frame_index: int) -> list[dict[str, float]]:
    """Back wall at y=3.5 m plus a person walking across x from -1 m to +1 m."""
    points = []
    for x in [i * 0.2 for i in range(-6, 7)]:
        points.append({"x": x, "y": 3.5, "z": 1.0, "velocity": 0.02})
    person_x = -1.0 + frame_index * 0.1
    points.append({"x": person_x, "y": 2.0, "z": 1.0, "velocity": 0.8})
    points.append({"x": person_x, "y": 2.1, "z": 0.8, "velocity": 0.7})
    return points


def main() -> None:
    mapper = SpaceMapper(SpaceMapConfig(decay_half_life_s=0))  # disable decay for determinism
    for frame in range(30):
        mapper.ingest(wall_and_moving_person_points(frame), timestamp=frame * 0.066)
    snap = mapper.snapshot()

    assert snap.width_cells == 98 and snap.height_cells == 50, (snap.width_cells, snap.height_cells)
    assert snap.structure_cell_count > 10, f"wall never promoted: {snap.structure_cell_count}"

    # The wall band around y=3.5 m must be promoted; the walk path at y=2.0 m
    # must never accumulate because those points are dynamic.
    wall_row = round((4.85 - 3.5) / 0.10)
    wall_hits = sum(
        1 for col in range(snap.width_cells) if snap.occupancy[wall_row * snap.width_cells + col] >= 1.0
    )
    assert wall_hits >= 10, f"wall row occupancy too sparse: {wall_hits}"

    person_row = round((4.85 - 2.0) / 0.10)
    person_hits = sum(
        snap.occupancy[person_row * snap.width_cells + col] for col in range(snap.width_cells)
    )
    assert person_hits == 0.0, f"dynamic trail leaked into static map: {person_hits}"

    # Snapshot must carry exactly the most recent dynamic points.
    assert len(snap.dynamic_points) == 2, snap.dynamic_points
    assert abs(snap.dynamic_points[0]["x"] - 1.9) < 0.11, snap.dynamic_points

    # Snapshots are copies: mutating the returned list cannot corrupt the model.
    snap.occupancy[0] = 123.0
    assert mapper.snapshot().occupancy[0] != 123.0

    # Out-of-range points are rejected; with no height band configured (the
    # stock IWR1843 firmware reports z=0 everywhere) a z=3.0 point still maps.
    before = mapper.snapshot().static_point_count
    mapper.ingest([{"x": 0.0, "y": 20.0, "z": 1.0, "velocity": 0.0},
                   {"x": 0.0, "y": 1.0, "z": 3.0, "velocity": 0.0}], timestamp=10.0)
    after_ingest = mapper.snapshot().static_point_count
    assert after_ingest - before == 1, (before, after_ingest)
    assert mapper.snapshot().dynamic_points == []

    # The optional height gate must still work when explicitly configured.
    gated = SpaceMapper(SpaceMapConfig(decay_half_life_s=0,
                                       point_height_band_m=(0.1, 2.4)))
    gated.ingest([{"x": 0.0, "y": 1.0, "z": 0.0, "velocity": 0.0},
                  {"x": 0.0, "y": 1.0, "z": 1.0, "velocity": 0.0}], timestamp=0.0)
    assert gated.snapshot().static_point_count == 1

    mapper.reset()
    after = mapper.snapshot()
    assert after.structure_cell_count == 0 and after.static_point_count == 0

    print(f"OK: wall cells={snap.structure_cell_count}, wall row hits={wall_hits}, "
          f"grid={snap.width_cells}x{snap.height_cells}")


if __name__ == "__main__":
    main()
