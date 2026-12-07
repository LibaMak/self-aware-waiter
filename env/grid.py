"""24x14 restaurant tile grid, station coordinates, collision, and cached A* pathfinding."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Set, Tuple

GRID_W: int = 24
GRID_H: int = 14

# Tile type codes
TILE_FLOOR = 0
TILE_WALL = 1
TILE_COUNTER = 2
TILE_TABLE = 3
TILE_TRASH = 4
TILE_REST = 5
TILE_DOOR = 6

# Station & table layout (col, row)
# Kitchen counter occupies cols 5..14, rows 1..2
KITCHEN_RECT_TILES = (5, 1, 10, 2)  # (x, y, w, h)
PICKUP_TILE = (8, 3)                # Walkable tile in front of pickup counter
PICKUP_VISUAL_TILE = (8, 2)
BELL_TILE = (13, 3)                 # Walkable tile in front of service bell
BELL_VISUAL_TILE = (13, 2)

# Trash can near back door (top-right)
TRASH_VISUAL_TILE = (21, 1)
TRASH_TILE = (20, 2)                # Walkable tile beside trash can

# Staff rest area (bottom-right corner)
REST_AREA_RECT_TILES = (18, 9, 5, 4)  # (x, y, w, h)
REST_SEAT_TILE = (20, 11)             # Walkable sofa/bench sitting tile
REST_LAMP_TILE = (22, 9)              # Blocked small table + lamp

# Entrance door & queue area (bottom-left)
DOOR_TILE = (0, 9)
DOOR_ENTRY_TILE = (1, 9)
QUEUE_TILES: Tuple[Tuple[int, int], ...] = (
    (1, 8),
    (2, 8),
    (1, 10),
    (2, 10),
    (1, 11),
    (2, 11),
)

# 4 tables, each occupying a 2x2 blocked footprint (top-left col, row)
TABLE_FOOTPRINTS: Tuple[Tuple[int, int], ...] = (
    (5, 5),   # Table 0: cols 5..6, rows 5..6
    (12, 5),  # Table 1: cols 12..13, rows 5..6
    (5, 9),   # Table 2: cols 5..6, rows 9..10
    (12, 9),  # Table 3: cols 12..13, rows 9..10
)

# Walkable service spots next to each table (waiter stands here to take order/serve/wipe)
TABLE_SERVICE_TILES: Tuple[Tuple[int, int], ...] = (
    (7, 6),
    (14, 6),
    (7, 10),
    (14, 10),
)

# Customer seated visual positions (top chair of each table, in tile coordinates)
TABLE_SEAT_POS: Tuple[Tuple[float, float], ...] = (
    (6.0, 4.7),
    (13.0, 4.7),
    (6.0, 8.7),
    (13.0, 8.7),
)

# Table center in tile coordinates
TABLE_CENTERS: Tuple[Tuple[float, float], ...] = (
    (6.0, 6.0),
    (13.0, 6.0),
    (6.0, 10.0),
    (13.0, 10.0),
)

WAITER_SPAWN = (10.0, 7.5)
HELPER_SPAWN = (15.0, 3.0)


class RestaurantGrid:
    """Static 24x14 tile map with cached A* pathfinding."""

    def __init__(self) -> None:
        self.width: int = GRID_W
        self.height: int = GRID_H
        self.tiles: List[List[int]] = [[TILE_FLOOR for _ in range(GRID_W)] for _ in range(GRID_H)]
        self.blocked: Set[Tuple[int, int]] = set()
        self.table_tiles: Set[Tuple[int, int]] = set()
        self._build_map()
        self._path_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[Tuple[int, int]]] = {}

    def _build_map(self) -> None:
        # Outer walls
        for x in range(GRID_W):
            self.tiles[0][x] = TILE_WALL
            self.tiles[GRID_H - 1][x] = TILE_WALL
            self.blocked.add((x, 0))
            self.blocked.add((x, GRID_H - 1))
        for y in range(GRID_H):
            self.tiles[y][0] = TILE_WALL
            self.tiles[y][GRID_W - 1] = TILE_WALL
            self.blocked.add((0, y))
            self.blocked.add((GRID_W - 1, y))

        # Entrance door opening on left wall (visual door, col 0 stays wall except door marker)
        for dy in (8, 9, 10):
            self.tiles[dy][0] = TILE_DOOR

        # Kitchen counter
        kx, ky, kw, kh = KITCHEN_RECT_TILES
        for y in range(ky, ky + kh):
            for x in range(kx, kx + kw):
                self.tiles[y][x] = TILE_COUNTER
                self.blocked.add((x, y))

        # Trash can
        tx, ty = TRASH_VISUAL_TILE
        self.tiles[ty][tx] = TILE_TRASH
        self.blocked.add((tx, ty))

        # Rest area floor & lamp obstacle
        rx, ry, rw, rh = REST_AREA_RECT_TILES
        for y in range(ry, ry + rh):
            for x in range(rx, rx + rw):
                if (x, y) not in self.blocked:
                    self.tiles[y][x] = TILE_REST
        self.blocked.add(REST_LAMP_TILE)

        # 4 tables (2x2 each)
        for fx, fy in TABLE_FOOTPRINTS:
            for dy in (0, 1):
                for dx in (0, 1):
                    pt = (fx + dx, fy + dy)
                    self.tiles[pt[1]][pt[0]] = TILE_TABLE
                    self.blocked.add(pt)
                    self.table_tiles.add(pt)

    def in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height

    def is_walkable(self, col: int, row: int) -> bool:
        return self.in_bounds(col, row) and (col, row) not in self.blocked

    def is_pos_walkable(self, x: float, y: float, radius: float = 0.28) -> bool:
        """Check circle-vs-tile collision for continuous waiter movement."""
        for ox in (-radius, radius):
            for oy in (-radius, radius):
                c = int(x + ox)
                r = int(y + oy)
                if not self.is_walkable(c, r):
                    return False
        return True

    def nearest_walkable(self, col: int, row: int) -> Tuple[int, int]:
        """Return (col, row) if walkable, else closest walkable tile."""
        col = max(1, min(self.width - 2, col))
        row = max(1, min(self.height - 2, row))
        if self.is_walkable(col, row):
            return (col, row)
        best: Optional[Tuple[int, int]] = None
        best_d = 9999
        for r in range(1, self.height - 1):
            for c in range(1, self.width - 1):
                if self.is_walkable(c, r):
                    d = abs(c - col) + abs(r - row)
                    if d < best_d:
                        best_d = d
                        best = (c, r)
        return best or (10, 7)

    def find_path(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Cached 4-connected A* pathfinding avoiding walls, counters, and tables."""
        s = self.nearest_walkable(start[0], start[1])
        g = self.nearest_walkable(goal[0], goal[1])
        if s == g:
            return [g]

        key = (s, g)
        cached = self._path_cache.get(key)
        if cached is not None:
            return list(cached)

        open_heap: List[Tuple[int, int, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (abs(s[0] - g[0]) + abs(s[1] - g[1]), 0, s))
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], int] = {s: 0}
        closed: Set[Tuple[int, int]] = set()

        while open_heap:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur == g:
                path: List[Tuple[int, int]] = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                # Exclude start tile if path has more than 1 tile
                result = path[1:] if len(path) > 1 else path
                self._path_cache[key] = result
                return list(result)

            if cur in closed:
                continue
            closed.add(cur)

            cx, cy = cur
            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if not self.is_walkable(nx, ny) or (nx, ny) in closed:
                    continue
                ng = cur_g + 1
                if ng < g_score.get((nx, ny), 1_000_000):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = cur
                    h = abs(nx - g[0]) + abs(ny - g[1])
                    heapq.heappush(open_heap, (ng + h, ng, (nx, ny)))

        return []


# Module-level shared grid instance (immutable static layout, shared A* cache across envs!)
SHARED_GRID = RestaurantGrid()
