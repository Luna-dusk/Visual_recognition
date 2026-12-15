"""Optimal rescue-route planning on the radar's occupancy grid.

Given the accumulated environment model (walls/furniture as occupied cells), a
rescue entry point and the fallen person's position, A* finds the shortest
obstacle-avoiding path in the radar's top-down frame.  The algorithm is
deterministic and runs in milliseconds, so the route can be recomputed
whenever the map or the person position changes.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RoutePlan:
    """A planned route in radar-frame metres."""

    reachable: bool
    path: list[tuple[float, float]] = field(default_factory=list)
    length_m: float = 0.0
    eta_s: float = 0.0
    start: tuple[float, float] = (0.0, 0.0)
    goal: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict:
        return {
            "reachable": self.reachable,
            "path": [[round(x, 2), round(y, 2)] for x, y in self.path],
            "length_m": round(self.length_m, 2),
            "eta_s": round(self.eta_s, 1),
            "start": [round(self.start[0], 2), round(self.start[1], 2)],
            "goal": [round(self.goal[0], 2), round(self.goal[1], 2)],
        }


class RescuePlanner:
    """A* over the occupancy grid with obstacle inflation.

    ``occupancy`` is row-major, row 0 at the farthest depth — the same layout
    ``SpaceMapper.snapshot`` produces.  Cells at or above ``obstacle_threshold``
    count as blocked, then blocked cells are dilated by ``clearance_m`` so the
    route keeps a person-sized margin from walls and furniture.
    """

    def __init__(
        self,
        width_cells: int,
        height_cells: int,
        cell_size_m: float,
        max_range_m: float,
        obstacle_threshold: float = 0.5,
        clearance_m: float = 0.25,
        walk_speed_mps: float = 1.2,
    ) -> None:
        self.width = width_cells
        self.height = height_cells
        self.cell = cell_size_m
        self.max_range = max_range_m
        self.obstacle_threshold = obstacle_threshold
        self.clearance_cells = max(1, int(round(clearance_m / cell_size_m)))
        self.walk_speed = walk_speed_mps

    # ------------------------------------------------------------ coordinates

    def to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Metres (radar frame) -> (row, col)."""
        col = int(round((x_m + self.max_range) / self.cell))
        row = int(round((self.max_range - y_m) / self.cell))
        return row, col

    def to_metres(self, row: int, col: int) -> tuple[float, float]:
        return (col * self.cell - self.max_range,
                self.max_range - row * self.cell)

    # ------------------------------------------------------------------ plan

    def plan(self, occupancy: list[float] | np.ndarray,
             start_xy: tuple[float, float],
             goal_xy: tuple[float, float]) -> RoutePlan:
        grid = np.asarray(occupancy, dtype=np.float32).reshape(self.height, self.width)
        blocked = grid >= self.obstacle_threshold
        blocked = self._dilate(blocked, self.clearance_cells)

        start = self._snap_free(*self.to_cell(*start_xy), blocked)
        goal = self._snap_free(*self.to_cell(*goal_xy), blocked)
        plan = RoutePlan(reachable=False, start=start_xy, goal=goal_xy)
        if start is None or goal is None:
            return plan

        path_cells = self._astar(blocked, start, goal)
        if not path_cells:
            return plan

        plan.path = [self.to_metres(row, col) for row, col in path_cells]
        plan.path[0] = (float(start_xy[0]), float(start_xy[1]))
        plan.path[-1] = (float(goal_xy[0]), float(goal_xy[1]))
        plan.length_m = sum(
            math.dist(plan.path[i - 1], plan.path[i]) for i in range(1, len(plan.path))
        )
        plan.eta_s = plan.length_m / self.walk_speed
        plan.reachable = True
        return plan

    # --------------------------------------------------------------- helpers

    @staticmethod
    def _dilate(blocked: np.ndarray, radius: int) -> np.ndarray:
        """Square dilation by ``radius`` cells (person clearance)."""
        if radius <= 0:
            return blocked
        result = blocked.copy()
        height, width = blocked.shape
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if dr == 0 and dc == 0:
                    continue
                shifted = np.zeros_like(blocked)
                src_r = slice(max(0, dr), height + min(0, dr))
                dst_r = slice(max(0, -dr), height + min(0, -dr))
                src_c = slice(max(0, dc), width + min(0, dc))
                dst_c = slice(max(0, -dc), width + min(0, -dc))
                shifted[dst_r, dst_c] = blocked[src_r, src_c]
                result |= shifted
        return result

    def _snap_free(self, row: int, col: int,
                   blocked: np.ndarray) -> tuple[int, int] | None:
        """Return the cell itself if free, else the nearest free cell nearby."""
        row = min(max(row, 0), self.height - 1)
        col = min(max(col, 0), self.width - 1)
        if not blocked[row, col]:
            return row, col
        for radius in range(1, 6):
            best = None
            best_distance = None
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    r, c = row + dr, col + dc
                    if not (0 <= r < self.height and 0 <= c < self.width):
                        continue
                    if blocked[r, c]:
                        continue
                    distance = dr * dr + dc * dc
                    if best_distance is None or distance < best_distance:
                        best, best_distance = (r, c), distance
            if best is not None:
                return best
        return None

    def _astar(self, blocked: np.ndarray, start: tuple[int, int],
               goal: tuple[int, int]) -> list[tuple[int, int]]:
        height, width = blocked.shape
        sqrt2 = math.sqrt(2.0)
        neighbours = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                      (-1, -1, sqrt2), (-1, 1, sqrt2), (1, -1, sqrt2), (1, 1, sqrt2))

        def heuristic(cell: tuple[int, int]) -> float:
            return math.hypot(cell[0] - goal[0], cell[1] - goal[1])

        open_heap: list[tuple[float, tuple[int, int]]] = [(heuristic(start), start)]
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        cost: dict[tuple[int, int], float] = {start: 0.0}
        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current == goal:
                path: list[tuple[int, int]] = []
                node: tuple[int, int] | None = current
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path
            base = cost[current]
            for dr, dc, step in neighbours:
                r, c = current[0] + dr, current[1] + dc
                if not (0 <= r < height and 0 <= c < width) or blocked[r, c]:
                    continue
                # No corner cutting: a diagonal move needs both orthogonals free.
                if dr and dc and (blocked[current[0] + dr, current[1]]
                                  or blocked[current[0], current[1] + dc]):
                    continue
                candidate = base + step
                neighbour = (r, c)
                if candidate < cost.get(neighbour, math.inf):
                    cost[neighbour] = candidate
                    came_from[neighbour] = current
                    heapq.heappush(open_heap, (candidate + heuristic(neighbour), neighbour))
        return []
