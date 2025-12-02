from typing import List
import heapq
import numpy as np
import smoke_ext

import config
from models import Vector, FireSource, WallSegment, Car, SmokeVent
from geometry import world_to_grid, distance_point_to_segment


def fires_to_array(fires):
    if not fires:
        return np.zeros((0, 2), dtype=np.float32)
    data = np.zeros((len(fires), 2), dtype=np.float32)
    for i, f in enumerate(fires):
        data[i, 0] = f.position.x
        data[i, 1] = f.position.y
    return data


def vents_to_array(vents):
    if not vents:
        return np.zeros((0, 4), dtype=np.float32)
    data = np.zeros((len(vents), 4), dtype=np.float32)
    for i, v in enumerate(vents):
        data[i, 0] = v.position.x
        data[i, 1] = v.position.y
        data[i, 2] = v.capacity
        data[i, 3] = v.radius
    return data


def create_smoke_grid():
    return np.zeros((config.GRID_H, config.GRID_W), dtype=np.float32)


def sample_smoke(smoke_grid, pos: Vector) -> float:
    gx, gy = world_to_grid(pos)
    return smoke_grid[gy][gx]


def update_smoke(smoke_grid, fires, vents, dt: float):
    fires_arr = fires_to_array(fires)
    vents_arr = vents_to_array(vents)

    smoke_ext.update_smoke_cpp(
        smoke_grid,
        fires_arr,
        vents_arr,
        float(dt),
        float(config.SMOKE_DIFF_COEFF),
        float(config.SMOKE_DECAY),
        float(config.SMOKE_SOURCE_STRENGTH),
        float(config.GRID_RES),
        float(config.SMOKE_WIND_VX),
        float(config.SMOKE_WIND_VY),
    )


from typing import List
import math
import heapq

import config
from models import WallSegment, Car, FireSource, Exit, Vector
from geometry import distance_point_to_segment


def compute_blocked_cells(walls: List[WallSegment],
                          cars: List[Car],
                          fires: List[FireSource]):
    blocked = [[False for _ in range(config.GRID_W)] for _ in range(config.GRID_H)]

    for gy in range(config.GRID_H):
        cy = (gy + 0.5) * config.GRID_RES
        for gx in range(config.GRID_W):
            cx = (gx + 0.5) * config.GRID_RES
            p = Vector(cx, cy)

            # 1) WALLS
            for w in walls:
                if distance_point_to_segment(p, w.start, w.end) < 0.25:
                    blocked[gy][gx] = True
                    break
            if blocked[gy][gx]:
                continue

            # 2) CARS
            for car in cars:
                if car.state == "gone":
                    continue

                if car.state == "abandoned" or car.speed < 0.5:
                    half_len = config.CAR_LENGTH * 0.5 + 0.3
                    half_wid = config.CAR_WIDTH * 0.5 + 0.3

                    if getattr(car, "doors_blocking", False):
                        half_wid += 0.4

                    if (abs(cx - car.position.x) <= half_len and
                        abs(cy - car.position.y) <= half_wid):
                        blocked[gy][gx] = True
                        break

            if blocked[gy][gx]:
                continue

            # 3) FIRE
            for fire in fires:
                if (p - fire.position).length() < 2.0:
                    blocked[gy][gx] = True
                    break

    return blocked



def compute_potential_fields(exits,
                             smoke_grid,
                             walls: List[WallSegment],
                             cars: List[Car],
                             fires: List[FireSource]):
    if not exits:
        return None, None

    h = config.GRID_H
    w = config.GRID_W
    inf = 1e9
    phi_smoke = [[inf for _ in range(w)] for _ in range(h)]
    blocked = compute_blocked_cells(walls, cars, fires)
    pq_smoke = []

    for ex in exits:
        gx, gy = world_to_grid(ex.position)
        if not blocked[gy][gx]:
            phi_smoke[gy][gx] = 0.0
            heapq.heappush(pq_smoke, (0.0, gx, gy))

    neighbors = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 2 ** 0.5), (-1, 1, 2 ** 0.5),
        (1, -1, 2 ** 0.5), (-1, -1, 2 ** 0.5),
    ]

    while pq_smoke:
        cost, x, y = heapq.heappop(pq_smoke)
        if cost > phi_smoke[y][x]:
            continue
        for dx, dy, dc in neighbors:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and not blocked[ny][nx]:
                cs = smoke_grid[ny][nx] * config.CS_FACTOR
                smoke_factor = 1.0 + config.SMOKE_PATH_BETA * (cs / config.SMOKE_MAX if config.SMOKE_MAX > 0 else 0.0)
                cy = (ny + 0.5) * config.GRID_RES
                path_factor = 1.0
                if cy < config.WALKWAY_HEIGHT:
                    path_factor = 0.7
                elif config.ROAD_Y_MIN <= cy <= config.ROAD_Y_MAX:
                    path_factor = 1.3
                step_cost = dc * config.GRID_RES * smoke_factor * path_factor
                new_cost = cost + step_cost
                if new_cost < phi_smoke[ny][nx]:
                    phi_smoke[ny][nx] = new_cost
                    heapq.heappush(pq_smoke, (new_cost, nx, ny))

    return None, phi_smoke
