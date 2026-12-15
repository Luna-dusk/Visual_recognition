"""2-D environment model built from the raw radar point cloud.

Static echoes (walls, furniture) and moving people are separated per frame by
the Doppler velocity already present in every TLV-1 point.  Static points are
accumulated into a top-down occupancy grid over the configured radar range so
the dashboard can draw the room layout the radar actually observes, with the
live person rendered on top of it.

The grid lives in the radar frame: ``+x`` is lateral (right positive),
``+y`` is depth away from the radar, matching the fall-detection features in
``main.extract_motion_frame``.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SpaceMapConfig:
    """Physical extent and accumulation behaviour of the environment model."""

    max_range_m: float = 4.85          # Match profile_motion.cfg unambiguous range
    cell_size_m: float = 0.10          # 10 cm cells -> ~97 x 97 grid
    static_velocity_threshold: float = 0.15  # |velocity| below this counts as static
    decay_half_life_s: float = 600.0   # Stale cells fade so moved furniture disappears
    promotion_hits: int = 5            # Observations before a cell becomes "structure"
    # Height gate is optional: the stock IWR1843 OOB firmware reports z = 0 for
    # every point (no elevation), so filtering on z would discard the entire
    # cloud.  Only set a band when the firmware actually outputs elevation.
    point_height_band_m: tuple[float, float] | None = None


@dataclass
class SpaceMapSnapshot:
    """Immutable view of the model for GUI/web publishing and file export."""

    width_cells: int
    height_cells: int
    cell_size_m: float
    max_range_m: float
    occupancy: list[float]             # Row-major, y-major (row 0 = farthest y)
    dynamic_points: list[dict[str, float]]
    static_point_count: int
    structure_cell_count: int
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "width_cells": self.width_cells,
            "height_cells": self.height_cells,
            "cell_size_m": self.cell_size_m,
            "max_range_m": self.max_range_m,
            "occupancy": self.occupancy,
            "dynamic_points": self.dynamic_points,
            "static_point_count": self.static_point_count,
            "structure_cell_count": self.structure_cell_count,
            "updated_at": self.updated_at,
        }


class SpaceMapper:
    """Accumulate static echoes into a top-down occupancy grid.

    All public methods are thread-safe so the UART pump thread can ingest
    frames while the GUI/web layer reads snapshots at its own pace.
    """

    def __init__(self, config: SpaceMapConfig | None = None) -> None:
        self.config = config or SpaceMapConfig()
        cfg = self.config
        self._width = int(math.ceil(cfg.max_range_m * 2.0 / cfg.cell_size_m)) + 1
        self._height = int(math.ceil(cfg.max_range_m / cfg.cell_size_m)) + 1
        # Row 0 is the farthest depth row; index = (row, col).
        self._hits = np.zeros((self._height, self._width), dtype=np.float32)
        self._last_decay = time.monotonic()
        self._static_point_count = 0
        self._dynamic_points: list[dict[str, float]] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ input

    def ingest(self, points: list[dict[str, float]], timestamp: float) -> None:
        """Fold one radar frame into the model; cheap enough for 15 Hz."""
        cfg = self.config
        static: list[tuple[int, int]] = []
        dynamic: list[dict[str, float]] = []
        for point in points:
            x, y, z = point.get("x", 0.0), point.get("y", 0.0), point.get("z", 0.0)
            velocity = point.get("velocity", 0.0)
            distance = math.hypot(x, y)
            if distance > cfg.max_range_m:
                continue
            if cfg.point_height_band_m is not None and not (
                cfg.point_height_band_m[0] <= z <= cfg.point_height_band_m[1]
            ):
                continue
            if abs(velocity) <= cfg.static_velocity_threshold:
                col = int(round((x + cfg.max_range_m) / cfg.cell_size_m))
                row = int(round((cfg.max_range_m - y) / cfg.cell_size_m))
                if 0 <= row < self._height and 0 <= col < self._width:
                    static.append((row, col))
            else:
                dynamic.append({"x": float(x), "y": float(y), "z": float(z),
                                "velocity": float(velocity)})
        with self._lock:
            self._decay_if_due(timestamp)
            for row, col in static:
                self._hits[row, col] += 1.0
            self._static_point_count += len(static)
            self._dynamic_points = dynamic

    # ----------------------------------------------------------------- output

    def snapshot(self) -> SpaceMapSnapshot:
        """Return a consistent copy for display or persistence."""
        with self._lock:
            cfg = self.config
            occupancy = self._hits / max(cfg.promotion_hits, 1)
            np.clip(occupancy, 0.0, 1.0, out=occupancy)
            structure_count = int(np.count_nonzero(self._hits >= cfg.promotion_hits))
            return SpaceMapSnapshot(
                width_cells=self._width,
                height_cells=self._height,
                cell_size_m=cfg.cell_size_m,
                max_range_m=cfg.max_range_m,
                occupancy=[float(v) for v in occupancy.ravel()],
                dynamic_points=list(self._dynamic_points),
                static_point_count=self._static_point_count,
                structure_cell_count=structure_count,
                updated_at=time.time(),
            )

    def reset(self) -> None:
        """Clear the accumulated structure, e.g. after relocating the radar."""
        with self._lock:
            self._hits.fill(0.0)
            self._static_point_count = 0
            self._dynamic_points = []

    # ----------------------------------------------------------------- helpers

    def _decay_if_due(self, timestamp: float) -> None:
        """Exponentially fade old hits so removed objects stop being drawn.

        Called with the ingest lock already held.  Decay runs on wall time, not
        frame count, so the map keeps decaying even across mode switches that
        pause ingest.
        """
        cfg = self.config
        now = time.monotonic()
        elapsed = now - self._last_decay
        if elapsed < 30.0 or cfg.decay_half_life_s <= 0:
            return
        factor = 0.5 ** (elapsed / cfg.decay_half_life_s)
        self._hits *= factor
        self._last_decay = now
