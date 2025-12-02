from typing import List, Optional
import math
import random

import config
from models import Car, Agent, Vector, FireSource, WallSegment
from smoke import sample_smoke

# ============================
# EVACUATION FROM CARS
# ============================

def _choose_seat_names(num: int) -> List[str]:
    """
    A simple passenger layout model:
    1 -> driver
    2 -> driver + front passenger
    3 -> + rear left
    4 -> + rear right
    """
    seats = ["driver", "front_passenger", "rear_left", "rear_right"]
    return seats[:max(0, min(num, len(seats)))]


def _seat_preferred_side(seat: str) -> str:
    if seat in ("driver", "rear_left"):
        return "left"
    return "right"


def _compute_exit_position(car: Car, seat: str, side: str, radius: float) -> Vector:
    dir_sign = car.direction

    if seat in ("driver", "front_passenger"):
        long_factor = 0.25    # front
    else:
        long_factor = -0.25   # rear

    x_offset = dir_sign * config.CAR_LENGTH * long_factor

    if side == "left":
        side_sign = -1.0 if dir_sign > 0 else 1.0
    else:
        side_sign = 1.0 if dir_sign > 0 else -1.0

    y_offset = side_sign * (config.CAR_WIDTH * 0.5 + radius + 0.05)

    px = car.position.x + x_offset
    py = car.position.y + y_offset

    py = max(radius + 0.05, min(config.WORLD_HEIGHT - radius - 0.05, py))

    return Vector(px, py)


def _side_blocked_for_exit(car: Car, side: str, radius: float) -> bool:
    """
    Approximate test for "blocked" doors:
    we treat doors as blocked if the side of the car is practically at
    the edge of the road / tunnel wall – there is no room to stand.
    """
    if side == "left":
        car_edge_y = car.position.y - config.CAR_WIDTH * 0.5
        return car_edge_y - radius < config.ROAD_Y_MIN + 0.1
    else:
        car_edge_y = car.position.y + config.CAR_WIDTH * 0.5
        return car_edge_y + radius > config.ROAD_Y_MAX - 0.1


def schedule_car_evacuation(car: Car):
    """
    Prepares a queue of evacuation tasks for passengers of a given car.

    Note:
    - we no longer stop the car immediately,
    - we do not change the state to 'abandoned' right away.
    First, in update_cars the car smoothly brakes to zero,
    and the exit process (timers) starts only after it has stopped.
    """
    if car.evac_started:
        return
    if car.state != "driving":
        return

    car.evac_started = True
    # do not touch car.state or car.speed – braking is handled by update_cars

    tasks = []
    seats = _choose_seat_names(max(1, car.occupants))

    # driver usually exits first
    for idx, seat in enumerate(seats):
        radius = max(0.15, random.gauss(config.AGENT_RADIUS_MEAN, config.AGENT_RADIUS_STD))
        mass = config.DEFAULT_MASS
        base_speed = max(0.6, random.gauss(config.DESIRED_SPEED_MEAN, config.DESIRED_SPEED_STD))

        preferred_side = _seat_preferred_side(seat)
        use_side = preferred_side

        extra_delay = 0.0
        if _side_blocked_for_exit(car, preferred_side, radius):
            # doors on the preferred side are against the wall – need to
            # "move across" to the other side of the car
            other_side = "right" if preferred_side == "left" else "left"
            use_side = other_side
            extra_delay = random.uniform(1.5, 3.0)  # longer exit time
        else:
            extra_delay = random.uniform(0.2, 0.8)

        base_exit_delay = 0.3 + 0.4 * idx
        total_delay = base_exit_delay + extra_delay

        pos = _compute_exit_position(car, seat, use_side, radius)

        tasks.append({
            "time_left": total_delay,
            "radius": radius,
            "mass": mass,
            "base_speed": base_speed,
            "pos": pos,
        })

    car.evac_tasks = tasks


def courtesy_probability_from_headway(headway: float) -> float:
    """
    Approximate model of courteous yielding:
    - small gap (dense traffic jam) -> high chance someone slows down and lets you in
    - large gap (light traffic) -> low chance.
    """
    h = max(headway, 0.1)
    H_DENSE = 8.0   # very dense
    H_SPARSE = 35.0  # light traffic

    if h <= H_DENSE:
        base = config.COURTESY_MAX_PROB
    elif h >= H_SPARSE:
        base = config.COURTESY_MIN_PROB
    else:
        t = (h - H_DENSE) / (H_SPARSE - H_DENSE)
        base = config.COURTESY_MAX_PROB - t * (config.COURTESY_MAX_PROB - config.COURTESY_MIN_PROB)

    return max(0.0, min(1.0, base + random.uniform(-0.05, 0.05)))


def driver_field_of_view_angle(speed: float) -> float:
    """
    Approximate driver's field-of-view angle in radians as a function of speed.
    At higher speeds the driver looks more "tunnel-like".
    """
    v_kmh = speed * 3.6
    if v_kmh < 30:
        angle_deg = 120
    elif v_kmh < 70:
        angle_deg = 100
    else:
        angle_deg = 80
    return math.radians(angle_deg)


def car_visibility_distance(cs: float, lights_on: bool, tunnel_lit: bool) -> float:
    """
    Visibility range of a car depending on smoke (cs),
    tunnel lighting and vehicle lights.
    """
    base = 60.0
    if tunnel_lit:
        base += 20.0
    if lights_on:
        base += 20.0

    if cs <= 0.2:
        return base
    elif cs <= 0.8:
        t = (cs - 0.2) / 0.6
        return base - t * (base - 25.0)
    elif cs <= 1.2:
        t = (cs - 0.8) / 0.4
        return 25.0 - t * (25.0 - 10.0)
    else:
        return 8.0


def ped_visibility_distance(cs: float, tunnel_lit: bool, vision_factor: float = 1.0) -> float:
    """Visibility range of a pedestrian (more conservative)."""
    base = 40.0
    if tunnel_lit:
        base += 15.0

    if cs <= 0.2:
        dist = base
    elif cs <= 0.8:
        t = (cs - 0.2) / 0.6
        dist = base - t * (base - 15.0)
    elif cs <= 1.2:
        t = (cs - 0.8) / 0.4
        dist = 15.0 - t * (15.0 - 6.0)
    else:
        dist = 4.0

    # individual "visual acuity" of the pedestrian
    factor = max(0.4, min(1.6, vision_factor))
    return dist * factor


# ============================
# PASSENGERS EXITING THE CAR
# ============================

def evacuate_car_occupants(car: Car, agents: List[Agent]):
    """
    Driver + passengers leave the car and become pedestrians
    AT THE CAR'S DOORS (we do not teleport them to the sidewalk).
    The car remains as an obstacle (state='abandoned'), doors may block passage.
    """
    if car.has_spawned_agents:
        return

    num = max(1, car.occupants)
    seats = _choose_seat_names(num)

    for seat in seats:
        radius = max(0.15, random.gauss(config.AGENT_RADIUS_MEAN, config.AGENT_RADIUS_STD))
        base_speed = max(0.8, random.gauss(config.DESIRED_SPEED_MEAN, config.DESIRED_SPEED_STD))

        preferred_side = _seat_preferred_side(seat)
        use_side = preferred_side

        # if the preferred side is against the wall / road edge – exit on the other side,
        # but here without additional delay (this is "instant" evacuation)
        if _side_blocked_for_exit(car, preferred_side, radius):
            use_side = "right" if preferred_side == "left" else "left"

        pos = _compute_exit_position(car, seat, use_side, radius)

        agents.append(Agent(
            pos=pos,
            radius=radius,
            mass=config.DEFAULT_MASS,
            base_speed=base_speed
        ))

    car.has_spawned_agents = True
    car.state = "abandoned"
    car.speed = 0.0
    car.random_brake_timer = 0.0
    car.random_brake_strength = 0.0

    # Dependence "doors block / do not block" on stress (hazard)
    # stress ~ hazard / leave_threshold
    denom = max(0.1, car.leave_threshold)
    stress = min(1.0, max(0.0, car.hazard / denom))

    p_close = (
        config.DOOR_CLOSE_PROB_LOW_STRESS * (1.0 - stress)
        + config.DOOR_CLOSE_PROB_HIGH_STRESS * stress
    )
    # if the doors are not properly closed -> they block the passage
    car.doors_blocking = (random.random() > p_close)


def injury_severity_from_speed(v_mps: float) -> str:
    """
    Pragmatic model of pedestrian injury severity as a function of impact speed.
    """
    v_kmh = v_mps * 3.6
    if v_kmh < 10:
        p_crit = 0.01
    elif v_kmh < 20:
        p_crit = 0.03
    elif v_kmh < 30:
        p_crit = 0.10
    elif v_kmh < 40:
        p_crit = 0.25
    elif v_kmh < 50:
        p_crit = 0.45
    elif v_kmh < 60:
        p_crit = 0.65
    elif v_kmh < 70:
        p_crit = 0.80
    else:
        p_crit = 0.95
    return "critical" if random.random() < p_crit else "minor"


# ============================
# CAR–PEDESTRIAN COLLISIONS
# ============================

def handle_car_pedestrian_collisions(cars: List[Car], agents: List[Agent]):
    """Car–pedestrian collisions (car rectangle + pedestrian radius)."""
    for car in cars:
        if car.state == "gone":
            continue

        for ag in agents:
            if ag.health <= 0.05:
                continue

            dx = ag.pos.x - car.position.x
            dy = ag.pos.y - car.position.y

            lon = car.direction * dx
            lat = dy

            if (
                -config.CAR_LENGTH * 0.5 - ag.radius
                <= lon
                <= config.CAR_LENGTH * 0.5 + ag.radius
                and abs(lat) <= (config.CAR_WIDTH * 0.5 + ag.radius)
            ):
                # minor "touch" at low speed – only push the pedestrian aside
                if car.speed < 1.0:
                    side_sign = 1.0 if ag.pos.y > car.position.y else -1.0
                    ag.pos.y = (
                        car.position.y
                        + side_sign * (config.CAR_WIDTH * 0.5 + ag.radius + 0.1)
                    )
                    ag.velocity *= 0.3
                    car.hazard += 0.1
                    continue

                impact_v = car.speed

                # if the driver is currently braking hard (large drop in speed),
                # the hit is somewhat milder
                if impact_v < 3.0:
                    damage = random.uniform(0.1, 0.3)
                    ag.health = max(0.0, ag.health - damage)
                    ag.fallen = True
                    ag.fallen_time_left = random.uniform(2.0, 8.0)
                    side_sign = 1.0 if ag.pos.y > car.position.y else -1.0
                    ag.pos.y = (
                        car.position.y
                        + side_sign * (config.CAR_WIDTH * 0.5 + ag.radius + 0.2)
                    )
                    car.speed *= 0.5
                    car.hazard += 0.3
                    continue

                # normal hit – random severity based on speed
                severity = injury_severity_from_speed(impact_v)
                if severity == "critical":
                    damage = random.uniform(0.5, 1.0)
                else:
                    damage = random.uniform(0.15, 0.5)
                ag.health = max(0.0, ag.health - damage)
                ag.fallen = True
                ag.fallen_time_left = random.uniform(5.0, 20.0)

                side_sign = 1.0 if ag.pos.y > car.position.y else -1.0
                ag.pos.y = (
                    car.position.y
                    + side_sign * (config.CAR_WIDTH * 0.5 + ag.radius + 0.2)
                )

                car.speed *= 0.5
                car.hazard += 0.5

                if not car.has_collided:
                    car.has_collided = True
                    r = random.random()
                    if r < 0.75:
                        car.collision_mode = "stay"
                    elif r < 0.95:
                        car.collision_mode = "stop_then_flee"
                    else:
                        car.collision_mode = "flee"
                    car.collision_timer = 0.0


# ============================
# WALLS AS OBSTACLES FOR CARS
# ============================

def distance_to_wall_ahead(car: Car, walls: List[WallSegment]) -> Optional[float]:
    """
    Distance along the driving direction to the nearest vertical wall
    that actually overlaps this car's lane (i.e. intersects its rectangle in Y).
    Returns None if there is no wall ahead in this lane.
    """
    dir_sign = car.direction

    car_y_min = car.position.y - config.CAR_WIDTH * 0.5 - 0.1
    car_y_max = car.position.y + config.CAR_WIDTH * 0.5 + 0.1

    best = None

    for w in walls:
        # we are interested in vertical segments (this is how obstacles are placed)
        if abs(w.start.x - w.end.x) > 1e-3:
            continue

        x_wall = w.start.x
        y_min = min(w.start.y, w.end.y)
        y_max = max(w.start.y, w.end.y)

        # no overlap in Y -> this wall is not in our lane
        if y_max < car_y_min or y_min > car_y_max:
            continue

        dx = (x_wall - car.position.x) * dir_sign
        if dx <= 0:
            continue

        if best is None or dx < best:
            best = dx

    return best


def clamp_car_against_walls(car: Car, walls: List[WallSegment]):
    """
    If the car gets too close to a vertical wall on its trajectory,
    stop it just before the obstacle. Works only if the wall overlaps
    the vertical range of the car (specific lane).
    """
    dir_sign = car.direction

    car_y_min = car.position.y - config.CAR_WIDTH * 0.5 - 0.1
    car_y_max = car.position.y + config.CAR_WIDTH * 0.5 + 0.1

    best_x_wall = None
    best_dx = None

    for w in walls:
        if abs(w.start.x - w.end.x) > 1e-3:
            continue

        x_wall = w.start.x
        y_min = min(w.start.y, w.end.y)
        y_max = max(w.start.y, w.end.y)

        if y_max < car_y_min or y_min > car_y_max:
            continue

        dx = (x_wall - car.position.x) * dir_sign
        # we are interested in being close to the wall in front
        if -config.CAR_LENGTH * 0.3 <= dx <= config.CAR_LENGTH * 0.6:
            if best_dx is None or dx < best_dx:
                best_dx = dx
                best_x_wall = x_wall

    if best_x_wall is not None:
        car.position.x = best_x_wall - dir_sign * (config.CAR_LENGTH * 0.5 + 0.2)
        if car.speed > 0:
            car.speed = 0.0
            car.random_brake_timer = 0.0
            car.random_brake_strength = 0.0


# ============================
# CAR–CAR COLLISIONS
# ============================

def car_car_collision_response(c1: Car, c2: Car):
    """Simple inelastic response to a car–car collision."""
    m1 = m2 = 1200.0

    p1 = c1.position
    p2 = c2.position
    rel = p2 - p1
    dist = rel.length()
    if dist < 1e-6:
        n = Vector(1, 0)
    else:
        n = rel / dist

    overlap = config.CAR_LENGTH * 0.5 + 0.2 - dist
    if overlap > 0.0:
        p1 -= 0.5 * overlap * n
        p2 += 0.5 * overlap * n
        c1.position = p1
        c2.position = p2

    v1 = Vector(c1.direction * c1.speed, 0)
    v2 = Vector(c2.direction * c2.speed, 0)
    v_rel = v1 - v2
    vn = v_rel.dot(n)

    if vn > 0:
        return

    e = 0.1  # very inelastic

    j = -(1 + e) * vn / (1 / m1 + 1 / m2)
    impulse = j * n

    v1_after = v1 + impulse / m1
    v2_after = v2 - impulse / m2

    c1.speed = max(0.0, v1_after.length())
    c2.speed = max(0.0, v2_after.length())

    c1.hazard += 0.5
    c2.hazard += 0.5
    c1.has_collided = True
    c2.has_collided = True


def handle_car_car_collisions_global(cars: List[Car]):
    """Detection and handling of car–car collisions (also between lanes)."""
    for i in range(len(cars)):
        c1 = cars[i]
        if c1.state == "gone":
            continue
        for j in range(i + 1, len(cars)):
            c2 = cars[j]
            if c2.state == "gone":
                continue

            dx = c1.position.x - c2.position.x
            dy = c1.position.y - c2.position.y

            if (
                abs(dx) <= config.CAR_LENGTH * 0.6
                and abs(dy) <= config.CAR_WIDTH * 0.6
            ):
                car_car_collision_response(c1, c2)


# ============================
# DEFINITION OF TRAFFIC LANES
# ============================

def define_lanes():
    """Definition of right-hand traffic lanes.

    In standard top view (X axis right, Y axis down):
    - the upper lanes (smaller Y) lead traffic to the LEFT  (direction = -1),
    - the lower lanes (larger Y) lead traffic to the RIGHT (direction = 1).

    """
    lanes = []
    for i in range(config.TOTAL_LANES):
        lane_center_y = config.ROAD_Y_MIN + (i + 0.5) * config.LANE_WIDTH

        if i < config.NUM_LANES_PER_DIR:
            direction = -1
        else:
            direction = 1

        lanes.append(
            {
                "index": i,
                "y": lane_center_y,
                "direction": direction,
            }
        )
    return lanes



# ============================
# SPAWN CARS
# ============================

def spawn_cars(cars: List[Car], lanes, dt: float, evacuation_started: bool):
    """Spawn cars before the tunnel, ensuring a safe gap from existing ones."""
    if evacuation_started:
        return

    min_headway = config.CAR_LENGTH * 2.0

    for lane in lanes:
        if random.random() >= config.CAR_SPAWN_RATE * dt:
            continue

        lane_index = lane["index"]
        direction = lane["direction"]
        lane_y = lane["y"]

        # Important: we check ALL cars in this lane, including those outside the visible "world"
        # (i.e. in the spawn zone), so we don't spawn one car on top of another.
        inside = [
            c
            for c in cars
            if c.lane_index == lane_index
            and c.direction == direction
            and c.state != "gone"
            # Removed the 0.0 <= c.position.x <= config.WORLD_WIDTH limit,
            # which caused ignoring cars in the spawn area and creating a "pile-up".
        ]

        if direction == 1:
            spawn_x = -config.SPAWN_MARGIN
            if inside:
                nearest = min(inside, key=lambda c: c.position.x)
                # We check the gap from the spawn point, not from the tunnel entrance (0.0),
                # so that cars do not wait until the predecessor moves "very far away".
                dist_to_spawn = nearest.position.x - spawn_x
                if dist_to_spawn < min_headway:
                    continue
        else:
            spawn_x = config.WORLD_WIDTH + config.SPAWN_MARGIN
            if inside:
                nearest = max(inside, key=lambda c: c.position.x)
                # Analogously for the other side
                dist_to_spawn = spawn_x - nearest.position.x
                if dist_to_spawn < min_headway:
                    continue

        desired_speed = max(
            6.0,
            random.gauss(
                config.CAR_DESIRED_SPEED_MEAN, config.CAR_DESIRED_SPEED_STD
            ),
        )
        if random.random() < 0.1:
            desired_speed = random.uniform(8.0, 12.0)

        max_off = (config.LANE_WIDTH / 2) * 0.8
        r = random.random()
        if r < 0.3:
            lat_pref = random.uniform(-max_off, -0.1 * config.LANE_WIDTH)
        elif r < 0.6:
            lat_pref = random.uniform(0.1 * config.LANE_WIDTH, max_off)
        else:
            lat_pref = random.uniform(-0.2 * config.LANE_WIDTH, 0.2 * config.LANE_WIDTH)
        lat_offset = lat_pref

        pos = Vector(spawn_x, lane_y + lat_offset)

        driver_type = "kombinator" if random.random() < config.KOMBINATOR_SHARE else "normal"

        new_car = Car(
            lane_index=lane_index,
            direction=direction,
            position=pos,
            speed=random.uniform(10.0, 15.0),
            desired_speed=desired_speed,
            lane_center_y=lane_y,
            lat_offset=lat_offset,
            lat_pref=lat_pref,
            driver_type=driver_type,
        )
        new_car.lane_change_cooldown = random.uniform(3.0, 5.0)
        cars.append(new_car)


# ============================
# LANE CHANGE – SAFER
# ============================

def try_lane_change(car: Car,
                    lanes: List[dict],
                    cars: List[Car],
                    fires: List[FireSource],
                    walls: List[WallSegment],
                    must_pass_obstacle: bool):
    """
    Attempt to change lane:
    - strict safety criteria: no car "side by side",
      safe gaps in front and behind as a function of speed.
    - if there is no space, a normal driver gives up; a "kombinator" may
      sometimes force their way in, but only at low speeds.
    """

    if car.changing_lane or car.lane_change_cooldown > 0.0:
        return

    current_lane = next((ln for ln in lanes if ln["index"] == car.lane_index), None)
    if current_lane is None:
        return

    direction = current_lane["direction"]
    current_index = current_lane["index"]

    # neighboring lanes in the same direction
    candidates: List[dict] = []
    for di in (-1, +1):
        idx = current_index + di
        lane_info = next((ln for ln in lanes if ln["index"] == idx), None)
        if lane_info is None:
            continue
        if lane_info["direction"] != direction:
            continue
        candidates.append(lane_info)

    if not candidates:
        return

    is_kombinator = getattr(car, "driver_type", "normal") == "kombinator"

    # ranking of candidates: prefer lanes without nearby obstacles and closer ones
    def lane_score(lane_info: dict) -> float:
        dummy = Car(**{**car.__dict__})
        dummy.lane_index = lane_info["index"]
        dummy.lane_center_y = lane_info["y"]
        dummy.position.y = lane_info["y"] + dummy.lat_offset
        dist_wall_target = distance_to_wall_ahead(dummy, walls)
        penalty = 0.0
        if dist_wall_target is not None:
            penalty += 1000.0 / max(dist_wall_target, 1.0)
        lane_delta = abs(lane_info["index"] - current_index)
        penalty += 5.0 * (lane_delta - 1)
        return penalty

    candidates.sort(key=lane_score)

    def lane_safe(lane_info: dict) -> bool:
        target_index = lane_info["index"]
        tdir = lane_info["direction"]
        lane_y = lane_info["y"]

        lane_cars = [c for c in cars
                     if c.lane_index == target_index
                     and c.direction == tdir
                     and c.state != "gone"]

        if not lane_cars:
            # no cars -> safe
            return True

        s_car = tdir * car.position.x
        v_self = max(0.0, car.speed)

        front_car = None
        back_car = None
        front_gap = float("inf")
        back_gap = float("inf")

        for other in lane_cars:
            if other is car:
                continue
            s_other = tdir * other.position.x
            dx = s_other - s_car
            # after the lane change we will be at height lane_y
            dy_future = other.position.y - lane_y

            # 1) hard "side by side" criterion:
            if abs(dx) < config.CAR_LENGTH * 0.8 and abs(dy_future) < config.CAR_WIDTH * 0.9:
                # someone is driving next to us – we do not squeeze in
                return False

            if dx >= 0:
                gap = dx - config.CAR_LENGTH
                if gap < front_gap:
                    front_gap = gap
                    front_car = other
            else:
                gap = -dx - config.CAR_LENGTH
                if gap < back_gap:
                    back_gap = gap
                    back_car = other

        # 2) required gaps front/back as a function of speed
        #    (dynamic gap model: larger speed difference -> larger gap)
        #    If we must avoid an obstacle (must_pass_obstacle), we are less picky.
        safety_factor = 0.6 if must_pass_obstacle else 1.0

        s0_front = 2.0 * safety_factor
        s0_back = 1.0 * safety_factor
        T_front = 1.0 * safety_factor
        T_back = 1.0 * safety_factor

        if front_car is not None:
            v_front = max(0.0, front_car.speed)
            dv_front = max(0.0, v_self - v_front)
            # how much we must be able to decelerate if it's slower ahead
            b_comf_front = 1.5
            extra_front = (dv_front * dv_front) / (2.0 * b_comf_front) if dv_front > 0.0 else 0.0
            front_required = s0_front + v_self * T_front + extra_front
            if front_gap < front_required:
                return False

        if back_car is not None:
            v_back = max(0.0, back_car.speed)
            dv_back = max(0.0, v_back - v_self)
            b_comf_back = 2.0
            extra_back = (dv_back * dv_back) / (2.0 * b_comf_back) if dv_back > 0.0 else 0.0
            back_required = s0_back + v_back * T_back + extra_back

            if back_gap < back_required:
                # normal driver without the need to avoid an obstacle -> gives up
                if not must_pass_obstacle and not is_kombinator:
                    return False

                # probability of courteous yielding
                p_courtesy = courtesy_probability_from_headway(back_gap)

                # "kombinator" has a higher chance to push in
                # If we must avoid an obstacle, we are also more determined
                if is_kombinator or must_pass_obstacle:
                    p_courtesy = min(1.0, p_courtesy + 0.35)

                r = random.random()
                if r > p_courtesy:
                    # no courtesy -> only "kombinator" may force a hard merge
                    if not is_kombinator and not must_pass_obstacle:
                        return False

                    # "kombinator": may force only at low speeds
                    if v_self > 8.0:  # ~30 km/h
                        return False

                    MIN_HARD_GAP = 1.0  # minimal gap to physically fit
                    if back_gap < MIN_HARD_GAP:
                        return False

                    # forced merge -> the rear car must brake hard
                    back_car.random_brake_timer = max(back_car.random_brake_timer, 1.5)
                    back_car.random_brake_strength = max(back_car.random_brake_strength, 2.5)
                else:
                    # courteous yielding: rear car gently slows down and creates space
                    desired_gap = back_required + 3.0
                    extra = max(0.0, desired_gap - back_gap)
                    if extra > 0.0:
                        back_car.random_brake_timer = max(back_car.random_brake_timer, 1.0)
                        back_car.random_brake_strength = max(back_car.random_brake_strength, 1.0)

        # 3) do not enter a lane with an obstacle just in front of us
        dummy = Car(**{**car.__dict__})
        dummy.lane_index = lane_info["index"]
        dummy.lane_center_y = lane_info["y"]
        dummy.position.y = lane_info["y"] + dummy.lat_offset
        dist_wall_target = distance_to_wall_ahead(dummy, walls)
        if dist_wall_target is not None and dist_wall_target < config.OBSTACLE_LANE_CHANGE_ZONE * 0.5:
            return False

        return True

    # try candidates in order of best score
    for lane_info in candidates:
        if lane_safe(lane_info):
            car.changing_lane = True
            car.lane_center_y_start = car.lane_center_y
            car.lane_center_y_target = lane_info["y"]
            car.new_lane_index = lane_info["index"]
            car.lane_change_progress = 0.0
            return


# ============================
# LATERAL MOTION / LANE CHANGE
# ============================

def update_car_lateral(car: Car, dt: float):
    """Lateral motion: slight "swimming" plus smooth lane change."""

    if car.lane_change_cooldown > 0.0:
        car.lane_change_cooldown = max(0.0, car.lane_change_cooldown - dt)

    # car almost stationary -> does not "dance" across the lane
    if not car.changing_lane and car.speed < 0.5:
        car.lat_vel *= 0.5
        car.lat_offset *= 0.9
        car.position.y = car.lane_center_y + car.lat_offset
        car.angle *= 0.8
        return

    if car.changing_lane:
        # smooth transition along a cosine trajectory
        L = 15.0  # CHANGE: reduced "length" of maneuver for faster lane change
        ds = max(car.speed, 2.0) * dt  # Enforce min. speed for progress (even when stopped there is a small movement)
        car.lane_change_progress += ds / L
        p = min(1.0, car.lane_change_progress)
        s = 0.5 - 0.5 * math.cos(math.pi * p)
        car.lane_center_y = car.lane_center_y_start + (car.lane_center_y_target - car.lane_center_y_start) * s

        dy = car.lane_center_y_target - car.lane_center_y_start
        if abs(dy) < 1e-4:
            sign = 0.0
        else:
            sign_y = 1.0 if dy > 0.0 else -1.0
            # positive angle = turn towards target lane, depending on driving direction
            sign = sign_y * car.direction

        max_yaw = math.radians(10.0)
        car.angle = max_yaw * math.sin(math.pi * p) * sign

        car.lat_offset *= 0.8  # damping of previous deviations

        if car.lane_change_progress >= 1.0 - 1e-4:
            car.changing_lane = False
            car.lane_center_y = car.lane_center_y_target
            car.lat_offset = 0.0
            car.angle = 0.0
            if car.new_lane_index is not None:
                car.lane_index = car.new_lane_index
                car.new_lane_index = None
            car.lane_change_progress = 0.0
            car.lane_center_y_start = car.lane_center_y

            # after lane change – longer cooldown so it does not "dance"
            if getattr(car, "driver_type", "normal") == "kombinator":
                car.lane_change_cooldown = random.uniform(2.0, 5.0)
            else:
                car.lane_change_cooldown = random.uniform(4.0, 7.0)

    else:
        # slight "swimming" within the lane + return to preferred offset
        lat_k = 1.5
        lat_damp = 2.0
        noise_amp = 0.15
        speed_factor = min(1.0, car.speed / 25.0)
        accel_lat = -lat_k * (car.lat_offset - car.lat_pref) - lat_damp * car.lat_vel
        accel_lat += noise_amp * speed_factor * random.uniform(-1.0, 1.0)
        car.lat_vel += accel_lat * dt
        car.lat_offset += car.lat_vel * dt

        max_off_lane = (config.LANE_WIDTH - config.CAR_WIDTH) * 0.5 - 0.05
        if max_off_lane < 0:
            max_off_lane = 0.0
        if car.lat_offset > max_off_lane:
            car.lat_offset = max_off_lane
            car.lat_vel *= -0.3
        elif car.lat_offset < -max_off_lane:
            car.lat_offset = -max_off_lane
            car.lat_vel *= -0.3

        car.angle *= 0.9

    car.position.y = car.lane_center_y + car.lat_offset

    # hard constraint: the car does not protrude outside the roadway
    if car.position.y < config.ROAD_Y_MIN + config.CAR_WIDTH * 0.5:
        car.position.y = config.ROAD_Y_MIN + config.CAR_WIDTH * 0.5
    elif car.position.y > config.ROAD_Y_MAX - config.CAR_WIDTH * 0.5:
        car.position.y = config.ROAD_Y_MAX - config.CAR_WIDTH * 0.5


# ============================
# HELPER FUNCTION FOR IDM ACCEL
# ============================

def calculate_idm_accel(car: Car, front_car: Optional[Car], direction: int) -> float:
    """Computes acceleration according to the IDM model for this car and the car in front."""
    v = car.speed
    v0 = car.desired_speed
    s0 = 1.5
    T = 1.2
    a = config.CAR_MAX_ACCEL
    b = config.CAR_MAX_DECEL

    if v0 <= 0.0:
        return 0.0

    gap = 1e6
    rel_speed = 0.0

    if front_car is not None:
        # compute effective gap (bumper to bumper)
        dx = direction * (front_car.position.x - car.position.x) - config.CAR_LENGTH
        gap = max(0.1, dx)
        rel_speed = car.speed - front_car.speed

    s_star = s0 + max(0.0, v * T + v * rel_speed / (2 * math.sqrt(a * b)))
    accel = a * (1 - (v / v0) ** 4 - (s_star / gap) ** 2)

    if gap < config.CAR_LENGTH * 0.5:
        accel = -b

    return accel


# ============================
# MAIN CAR UPDATE
# ============================

def update_cars(cars: List[Car],
                lanes,
                dt: float,
                fires: List[FireSource],
                smoke_grid,
                evacuation_started: bool,
                agents: List[Agent],
                lights_on: bool,
                walls: List[WallSegment]):
    """
    Main car motion update:
    - longitudinal motion (IDM),
    - intelligent deceleration in front of pedestrians,
    - reaction to fire, smoke and walls/obstacles,
    - safe lane change (when reasonable),
    - collisions with pedestrians and other cars.
    """
    for lane in lanes:
        lane_index = lane["index"]
        direction = lane["direction"]

        # BUILDING A LIST OF VEHICLES "VISIBLE" IN THIS LANE
        # Important: we include not only cars physically assigned to the lane,
        # but also those ENTERING this lane (changing_lane + new_lane_index).
        # This way cars in the target lane "see" the intruder as an obstacle in front.
        lane_cars_visible = []
        for c in cars:
            if c.state == "gone":
                continue
            if c.direction != direction:
                continue

            # Case 1: car is driving in this lane
            if c.lane_index == lane_index:
                lane_cars_visible.append(c)
            # Case 2: car is changing INTO this lane (intruder that must be seen)
            elif c.changing_lane and c.new_lane_index == lane_index:
                lane_cars_visible.append(c)

        # sort by position
        lane_cars_visible.sort(key=lambda c: direction * c.position.x)

        for i, car in enumerate(lane_cars_visible):
            if car.state == "abandoned":
                continue

            # NOTE: we compute physics only for cars that formally belong to the currently
            # processed lane (lane_index). Intruder cars (merging in) are here only
            # to act as an obstacle (front) for others, but their own physics
            # will be computed in the loop iteration for their original lane (source lane).
            if car.lane_index != lane_index:
                continue

            # find car ahead in this lane
            front = lane_cars_visible[i + 1] if i + 1 < len(lane_cars_visible) else None

            # --- base IDM acceleration (relative to car ahead) ---
            accel = calculate_idm_accel(car, front, direction)

            # --- CHANGE: ACCELERATION PRIORITY WHEN CHANGING LANE FROM STANDSTILL ---
            accel_lc = 0.0
            if car.changing_lane:
                # 1. Slight acceleration to maintain maneuver dynamics
                accel_lc = 0.5
                # 2. If we are standing/barely moving and want to change lane, enforce higher acceleration
                if car.speed < 1.0:
                    accel_lc = 1.0

                # During a lane change the car has more tolerance for approaching the front
                # (unless it must emergency brake for an obstacle or pedestrian, handled below)
                # We dampen IDM so there is no oscillation during the maneuver (but only if IDM was negative)
                if accel < 0:
                    accel = min(accel, -0.5)  # gentler IDM braking

                # Combine accel_lc with IDM
                accel = max(accel, accel_lc)

            # --- SAFETY CORRECTION DURING LANE CHANGE ---
            # If we change lane, we must check that we do not drive into the trunk
            # of someone on the NEW lane. The IDM above uses distance on the old lane.
            if car.changing_lane and car.new_lane_index is not None:
                # search for leader on the new lane
                target_lane_cars = [
                    c for c in cars
                    if c.state != "gone"
                    and c.direction == direction
                    and (c.lane_index == car.new_lane_index or
                         (c.changing_lane and c.new_lane_index == car.new_lane_index))
                ]
                target_lane_cars.sort(key=lambda c: direction * c.position.x)

                # find leader on the new lane (first car ahead of us)
                target_front = None
                my_s = direction * car.position.x
                for candidate in target_lane_cars:
                    if candidate is car:
                        continue
                    cand_s = direction * candidate.position.x
                    if cand_s > my_s:
                        target_front = candidate
                        break  # sorted, so this is the closest

                if target_front is not None:
                    # compute accel relative to car on target lane
                    accel_target = calculate_idm_accel(car, target_front, direction)
                    # choose the safer (smaller) acceleration
                    accel = min(accel, accel_target)

            # --- random braking ---
            if car.random_brake_timer > 0.0:
                accel -= car.random_brake_strength
                car.random_brake_timer -= dt
            else:
                if random.random() < config.RANDOM_BRAKE_RATE * dt and car.speed > 5.0:
                    car.random_brake_timer = random.uniform(0.5, 2.0)
                    car.random_brake_strength = random.uniform(1.0, 3.0)

            # --- fire and smoke ---
            dist_fire_min = None
            smoke_here = 0.0
            cs = 0.0

            if fires:
                dist_fire_min = float("inf")
                for fire in fires:
                    df = direction * (fire.position.x - car.position.x)
                    if df >= 0 and df < dist_fire_min:
                        dist_fire_min = df
                if dist_fire_min == float("inf"):
                    dist_fire_min = None

                smoke_here = sample_smoke(smoke_grid, car.position)
                cs = smoke_here * config.CS_FACTOR
                jam_factor = 0.0
                if front is not None:
                    # gap computed in calculate_idm_accel is local,
                    # here we need an explicit one
                    dx = direction * (front.position.x - car.position.x) - config.CAR_LENGTH
                    gap_temp = max(0.1, dx)
                    if gap_temp < 10.0:
                        jam_factor = (10.0 - gap_temp) / 10.0

                hazard_rate = 0.0
                if evacuation_started:
                    # smoke
                    if cs > 0.05:
                        hazard_rate += 0.4 * (
                            cs / config.SMOKE_MAX if config.SMOKE_MAX > 0 else 0.0
                        )
                    # fire ahead
                    if dist_fire_min is not None and dist_fire_min > 0 and dist_fire_min < 80.0:
                        hazard_rate += 0.6 * (1.0 - dist_fire_min / 80.0)
                    # fire behind – stress, but it makes sense to drive towards the exit
                    if dist_fire_min is not None and dist_fire_min < 0 and abs(dist_fire_min) < 50.0:
                        hazard_rate += 0.3
                    # traffic jam near fire
                    if jam_factor > 0:
                        hazard_rate += 0.5 * jam_factor

                car.hazard += hazard_rate * dt

                # --- decision: keep driving or abandon the car? ---
                if evacuation_started and car.state == "driving" and not car.has_spawned_agents:
                    if car.hazard >= car.leave_threshold:
                        # Does it make more sense to escape by car?
                        can_drive_out = False
                        if dist_fire_min is None:
                            # fire position unknown yet -> try to drive
                            can_drive_out = True
                        else:
                            if dist_fire_min < 0:
                                # fire behind – escape by car towards exit
                                can_drive_out = True
                            else:
                                # fire ahead
                                # if it's far away, low smoke and no heavy jam -> drive
                                if dist_fire_min > 80.0 and cs < 0.4 and jam_factor < 0.3:
                                    can_drive_out = True

                        if not can_drive_out:
                            # driver gives up driving, people leave the car
                            schedule_car_evacuation(car)
                            # after exiting the car – treat as obstacle, do not accelerate
                            accel = min(accel, 0.0)

                # soft deceleration near fire (for those still driving)
                if dist_fire_min is not None and 0 < dist_fire_min < 100.0:
                    fire_factor = max(0.0, min(1.0, dist_fire_min / 100.0))
                    v_fire = car.desired_speed * (0.2 + 0.8 * fire_factor)
                    k_fire = 0.5
                    accel_fire = k_fire * (v_fire - car.speed)
                    accel = min(accel, accel_fire)

            # --- reaction to wall/obstacle ahead ---
            dist_wall = distance_to_wall_ahead(car, walls)
            if dist_wall is not None:
                # subtract half car length and desired margin.
                # Margin is taken from config.CAR_STOP_GAP_TO_WALL so cars
                # do NOT "stick" to the obstacle.
                desired_gap_to_wall = config.CAR_STOP_GAP_TO_WALL
                dist_bumper_to_wall = dist_wall - config.CAR_LENGTH * 0.5
                stop_dist = max(0.0, dist_bumper_to_wall - desired_gap_to_wall)

                if stop_dist < 0.1 and car.speed < 0.1:
                    # car stands right in front of the wall
                    accel = -config.CAR_MAX_DECEL
                    car.speed = 0.0
                else:
                    # smooth approach:
                    # compute safe max speed for the given distance to target (stop_dist)
                    # v_limit = sqrt(2 * a_comfortable * distance)
                    # assume comfortable braking around 2.0 m/s^2
                    v_limit = math.sqrt(2.0 * 2.0 * stop_dist)

                    # if we drive too fast relative to v_limit, brake
                    if car.speed > v_limit:
                        # required deceleration to stop exactly at the target
                        # if stop_dist is very small, avoid division by zero via max(..., 0.1)
                        req_decel = (car.speed ** 2) / (2 * max(stop_dist, 0.1))
                        # limit so physics is not "brick wall", but strong enough to stop
                        accel = min(accel, -req_decel)
                    else:
                        # we are below the speed limit, we may "roll" forward,
                        # but do not accelerate strongly.
                        # IDM may want to accelerate, so we clip acceleration
                        # to a value that will not exceed v_limit in the next step.
                        accel = min(accel, 1.0)  # gentle approach

            # --- decision to abandon the car and evacuate passengers ---
            if evacuation_started and car.state == "driving":
                stuck = False

                # very small gap to car ahead + almost standstill
                if front is not None:
                    dx_front = direction * (front.position.x - car.position.x) - config.CAR_LENGTH
                    gap_front = max(0.0, dx_front)
                    if gap_front < 2.0 and car.speed < 1.0:
                        stuck = True

                # wall / obstacle close ahead
                if dist_wall is not None and dist_wall < 5.0 and car.speed < 1.0:
                    stuck = True

                # fire very close
                if dist_fire_min is not None and dist_fire_min < 25.0:
                    stuck = True

                # if hazard exceeded the individual threshold and we are trapped -> exit
                if stuck and car.hazard >= car.leave_threshold:
                    schedule_car_evacuation(car)

            # --- pedestrian visibility and emergency braking ---
            vis_dist = car_visibility_distance(cs, lights_on, tunnel_lit=lights_on)
            fov_angle = driver_field_of_view_angle(car.speed)

            closest_ped_dist = None
            closest_ped = None
            heading = 0.0 if direction > 0 else math.pi
            dir_vec = Vector(math.cos(heading), math.sin(heading))

            for ag in agents:
                if ag.health <= 0.1:
                    continue
                rel = ag.pos - car.position
                s_long = rel.dot(dir_vec)
                if s_long <= 0 or s_long > vis_dist:
                    continue
                lateral = rel - s_long * dir_vec
                d_lat = lateral.length()
                max_lat = config.CAR_WIDTH * 1.2 + ag.radius
                if d_lat > max_lat:
                    continue
                angle = math.atan2(rel.y, rel.x)
                d_angle = abs((angle - heading + math.pi) % (2 * math.pi) - math.pi)
                if d_angle > fov_angle * 0.5:
                    continue

                if closest_ped_dist is None or s_long < closest_ped_dist:
                    closest_ped_dist = s_long
                    closest_ped = ag

            if closest_ped is not None and car.speed > 0.5:
                car.ped_visible_time += dt
                if car.ped_visible_time >= car.driver_reaction_time:
                    safe_margin = 2.0
                    stop_dist = max(closest_ped_dist - safe_margin, 0.5)
                    required_decel = (car.speed ** 2) / (2 * stop_dist)
                    required_decel = min(required_decel, config.CAR_MAX_DECEL * 1.5)
                    accel = min(accel, -required_decel)
            else:
                car.ped_visible_time = 0.0

            # --- lane change decision ---
            # Only if we are not already changing
            if not car.changing_lane:
                need_lane_change = False
                front_slow = False
                # compute gap again for lane change logic (previously used for IDM)
                gap_lc = 1e6
                if front is not None:
                    gap_lc = max(0.1, direction * (front.position.x - car.position.x) - config.CAR_LENGTH)

                if front is not None and gap_lc < config.LANE_CHANGE_LOOK_AHEAD and front.speed < car.speed - 2.0:
                    need_lane_change = True
                    front_slow = True
                if fires and dist_fire_min is not None and dist_fire_min < config.LANE_CHANGE_LOOK_AHEAD:
                    need_lane_change = True
                if dist_wall is not None and dist_wall < config.LANE_CHANGE_LOOK_AHEAD:
                    need_lane_change = True

                if need_lane_change:
                    must_pass = (dist_wall is not None) or (
                        fires and dist_fire_min is not None and dist_fire_min < 50.0
                    )
                    try_lane_change(car, lanes, cars, fires, walls, must_pass_obstacle=must_pass)

            # --- gentle braking for cars that have started evacuation ---
            if car.evac_started and car.state == "driving":
                # Target speed is 0, but we brake with comfortable deceleration
                # so there is no "instant stop" effect.
                brake_tau = 2.0  # ~time to reach zero [s]
                desired_v = 0.0
                brake_accel = (desired_v - car.speed) / max(0.5, brake_tau)
                # choose more braking acceleration (smaller value)
                accel = min(accel, brake_accel)


            # --- Physics application (speed, position) ---
            # Acceleration limits
            accel = max(-config.CAR_MAX_DECEL, min(config.CAR_MAX_ACCEL, accel))

            car.speed += accel * dt
            if car.speed < 0:
                car.speed = 0

            # Longitudinal motion
            dx = car.direction * car.speed * dt
            car.position.x += dx

            # Lateral motion (lane change)
            update_car_lateral(car, dt)

            # Protection against leaving the simulation world
            if car.direction == 1:
                if car.position.x > config.WORLD_WIDTH + 100:
                    car.state = "gone"
            else:
                if car.position.x < -100:
                    car.state = "gone"

            # Reaction to walls (hard position correction)
            clamp_car_against_walls(car, walls)

            # If the car has started evacuation and has practically stopped,
            # from this moment we treat it as abandoned (static obstacle).
            if car.evac_started and car.state == "driving" and car.speed < 0.2:
                car.state = "abandoned"
                car.speed = 0.0
                car.random_brake_timer = 0.0
                car.random_brake_strength = 0.0
                car.changing_lane = False
                car.lane_change_progress = 0.0
                car.new_lane_index = None


    # --- Spawning passengers that have exited cars ---
    for car in cars:
        if not car.evac_started or not car.evac_tasks or car.state != "abandoned":
            continue

        remaining = []
        for task in car.evac_tasks:
            task["time_left"] -= dt
            if task["time_left"] <= 0.0:
                # this is where the pedestrian physically appears at a specific door
                ag = Agent(
                    pos=Vector(task["pos"].x, task["pos"].y),
                    radius=task["radius"],
                    mass=task["mass"],
                    base_speed=task["base_speed"],
                )
                agents.append(ag)
            else:
                remaining.append(task)

        car.evac_tasks = remaining
        if not remaining:
            car.has_spawned_agents = True

    # --- Collisions (global) ---
    handle_car_pedestrian_collisions(cars, agents)
    handle_car_car_collisions_global(cars)
