from typing import Tuple, List

import config
from models import Vector, WallSegment


def distance_point_to_segment(p: Vector, a: Vector, b: Vector) -> float:
    ap = p - a
    ab = b - a
    ab_len2 = ab.length_squared()
    if ab_len2 == 0.0:
        return ap.length()
    t = max(0.0, min(1.0, ap.dot(ab) / ab_len2))
    proj = a + t * ab
    return (p - proj).length()


def segments_intersect(p1: Vector, p2: Vector, q1: Vector, q2: Vector) -> bool:
    def ccw(a, b, c):
        return (c.y - a.y) * (b.x - a.x) > (b.y - a.y) * (c.x - a.x)

    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


def line_intersects_any_wall(p1: Vector, p2: Vector, walls: List[WallSegment]) -> bool:
    for w in walls:
        if segments_intersect(p1, p2, w.start, w.end):
            return True
    return False


def world_to_grid(pos: Vector) -> Tuple[int, int]:
    gx = int(pos.x / config.GRID_RES)
    gy = int(pos.y / config.GRID_RES)
    gx = max(0, min(config.GRID_W - 1, gx))
    gy = max(0, min(config.GRID_H - 1, gy))
    return gx, gy


def world_to_screen(pos: Vector, camera_offset: Vector, camera_zoom: float) -> Tuple[int, int]:
    sx = pos.x * camera_zoom * config.BASE_SCALE + camera_offset.x
    sy = pos.y * camera_zoom * config.BASE_SCALE + camera_offset.y
    return int(sx), int(sy)


def screen_to_world(sx: int, sy: int, camera_offset: Vector, camera_zoom: float) -> Vector:
    wx = (sx - camera_offset.x) / (camera_zoom * config.BASE_SCALE)
    wy = (sy - camera_offset.y) / (camera_zoom * config.BASE_SCALE)
    return Vector(wx, wy)
