from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import random

import pygame
from pygame.math import Vector2

import config

Vector = Vector2

@dataclass
class SmokeVent:
    position: Vector
    capacity: float = 1.5    # how much "smoke" it removes per second (mesh units)
    radius: float = 20.0     # promień skutecznego działania [m]


@dataclass
class WallSegment:
    start: Vector
    end: Vector


@dataclass
class Exit:
    position: Vector
    width: float = 1.5


@dataclass
class FireSource:
    position: Vector


@dataclass
class Agent:
    pos: Vector
    radius: float
    mass: float
    base_speed: float
    desired_dir: Vector = field(default_factory=lambda: Vector(1, 0))
    last_desired_dir: Vector = field(default_factory=lambda: Vector(1, 0))
    velocity: Vector = field(default_factory=lambda: Vector(0, 0))
    health: float = 1.0
    time_since_start: float = 0.0
    recent_cells: List[Tuple[int, int]] = field(default_factory=list)
    fallen: bool = False
    fallen_time_left: float = 0.0
    stuck_time: float = 0.0
    vision_factor: float = field(default_factory=lambda: random.uniform(0.85, 1.15))

    def color(self):
        h = max(0.0, min(1.0, self.health))
        base = pygame.Color(40, 220, 40)
        dark = pygame.Color(10, 20, 10)
        r = dark.r + int(h * (base.r - dark.r))
        g = dark.g + int(h * (base.g - dark.g))
        b = dark.b + int(h * (base.b - dark.b))
        if self.fallen or self.health <= 0.05:
            return pygame.Color(120, 30, 30)
        return pygame.Color(r, g, b)


@dataclass
class Car:
    lane_index: int
    direction: int  # +1 / -1
    position: Vector
    speed: float
    desired_speed: float
    lane_center_y: float
    lat_offset: float
    lat_pref: float
    lat_vel: float = 0.0

    angle: float = 0.0  # caf yaw (rad)

    random_brake_timer: float = 0.0
    random_brake_strength: float = 0.0

    hazard: float = 0.0
    leave_threshold: float = field(default_factory=lambda: random.uniform(0.7, 2.0))

    driver_reaction_time: float = field(
        default_factory=lambda: max(0.7, min(2.5, random.gauss(1.2, 0.3)))
    )
    ped_visible_time: float = 0.0

    has_spawned_agents: bool = False

    occupants: int = field(
        default_factory=lambda: random.choices(
            [1, 2, 3, 4],
            weights=[0.6, 0.25, 0.1, 0.05],
        )[0]
    )

    has_collided: bool = False
    collision_mode: Optional[str] = None  # None / stay / stop_then_flee / flee
    collision_timer: float = 0.0

    state: str = "driving"  # driving / abandoned / gone

    # "normal" or "combinator" (aggressive)
    driver_type: str = "normal"

    # whether the door has been left open and is narrowing the passage
    doors_blocking: bool = False

    # passenger evacuation task queue (delayed spawn at door)
    evac_tasks: List[dict] = field(default_factory=list)
    evac_started: bool = False

    # lane change
    lane_center_y_target: float = 0.0
    lane_center_y_start: float = 0.0
    lane_change_progress: float = 0.0
    lane_change_cooldown: float = 0.0
    changing_lane: bool = False
    new_lane_index: Optional[int] = None

    vision_factor: float = field(default_factory=lambda: random.uniform(0.8, 1.2))
