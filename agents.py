from typing import List
import math
import random

import config
from models import Agent, Vector, Exit, WallSegment, FireSource, Car
from geometry import world_to_grid, line_intersects_any_wall, distance_point_to_segment
from smoke import sample_smoke


def speed_factor_from_cs(cs: float) -> float:
    if cs <= 0.2:
        return 1.0
    if cs >= 1.2:
        return 0.25
    t = (cs - 0.2) / 1.0
    return max(0.25, 1.0 - 0.6 * t)


def _segment_intersects_car_aabb(p1: Vector, p2: Vector, car: Car) -> bool:
    """
    Checks whether segment p1–p2 intersects the rectangular body of the car
    approximated by an axis-aligned bounding box (AABB) around the car center.
    We use it only to check if there is a "straight" path to the exit
    without cutting through a car.
    """
    half_len = config.CAR_LENGTH * 0.5 + 0.1
    half_wid = config.CAR_WIDTH * 0.5 + 0.1

    min_x = car.position.x - half_len
    max_x = car.position.x + half_len
    min_y = car.position.y - half_wid
    max_y = car.position.y + half_wid

    dx = p2.x - p1.x
    dy = p2.y - p1.y

    tmin = 0.0
    tmax = 1.0

    # X axis
    if abs(dx) < 1e-8:
        if p1.x < min_x or p1.x > max_x:
            return False
    else:
        tx1 = (min_x - p1.x) / dx
        tx2 = (max_x - p1.x) / dx
        if tx1 > tx2:
            tx1, tx2 = tx2, tx1
        tmin = max(tmin, tx1)
        tmax = min(tmax, tx2)
        if tmin > tmax:
            return False

    # Y axis
    if abs(dy) < 1e-8:
        if p1.y < min_y or p1.y > max_y:
            return False
    else:
        ty1 = (min_y - p1.y) / dy
        ty2 = (max_y - p1.y) / dy
        if ty1 > ty2:
            ty1, ty2 = ty2, ty1
        tmin = max(tmin, ty1)
        tmax = min(tmax, ty2)
        if tmin > tmax:
            return False

    return True


def exit_visible(agent_pos: Vector,
                 exit_pos: Vector,
                 walls: List[WallSegment],
                 cars: List[Car]) -> bool:
    """
    Returns True only when there is neither a wall
    nor a car body treated as an obstacle between the agent and the exit.
    Thanks to this, pedestrians do not try to "squeeze into" abandoned cars.
    """
    # first the regular tunnel walls
    if line_intersects_any_wall(agent_pos, exit_pos, walls):
        return False

    # additionally, we treat stationary / abandoned cars as mini-walls
    for car in cars:
        if car.state == "gone":
            continue

        # a moving car does not block a straight path to the exit – we react to it
        # via forces and collisions; here we only block bodies that actually
        # "block" the way
        if car.state != "abandoned" and car.speed > 0.5:
            continue

        if _segment_intersects_car_aabb(agent_pos, exit_pos, car):
            return False

    return True


def choose_goal_direction(agent: Agent,
                          exits: List[Exit],
                          walls: List[WallSegment],
                          phi_dist,
                          phi_smoke,
                          smoke_grid,
                          cars: List[Car]) -> Vector:
    """
    Choose a walking direction to the nearest exit while taking into account:
    - tunnel walls,
    - abandoned / stationary cars (treated as obstacles),
    - local smoke potential map (phi_smoke),
    - a simple memory of recently visited cells.
    Thanks to this, pedestrians do not try to go "straight through a car",
    but immediately look for a path around it.
    """
    if not exits:
        return Vector(1, 0)

    # 1) Nearest exit in the Euclidean sense
    closest_exit = min(exits, key=lambda ex: (ex.position - agent.pos).length_squared())
    vec = closest_exit.position - agent.pos
    dist = vec.length()
    if dist < 1e-6:
        return Vector(1, 0)
    direct_dir = vec / dist

    # 2) If the straight path is clear (no walls or cars) – go straight
    if exit_visible(agent.pos, closest_exit.position, walls, cars):
        return direct_dir

    # 3) Otherwise use the potential map (phi_smoke),
    #    but additionally reject directions that immediately lead
    #    into a car body.
    if phi_smoke is None:
        return direct_dir

    gx, gy = world_to_grid(agent.pos)
    h = config.GRID_H
    w = config.GRID_W
    if not (0 <= gx < w and 0 <= gy < h):
        # outside the grid – conservatively point towards the exit
        return direct_dir

    best_val = phi_smoke[gy][gx]
    best_dir = None  # type: ignore[assignment]

    neighbours = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (-1, 1), (1, -1), (-1, -1),
    ]

    for dx, dy in neighbours:
        nx, ny = gx + dx, gy + dy
        if not (0 <= nx < w and 0 <= ny < h):
            continue

        # world coordinates of the neighbor cell center
        cell_center = Vector(
            (nx + 0.5) * config.GRID_RES,
            (ny + 0.5) * config.GRID_RES,
        )

        # we do not choose a direction where even on a very short segment
        # we would already have to "enter" an abandoned car body
        blocked_by_car = False
        for car in cars:
            if car.state == "gone":
                continue
            # a moving car is treated as a dynamic object, not a static obstacle
            if car.state != "abandoned" and car.speed > 0.5:
                continue
            if _segment_intersects_car_aabb(agent.pos, cell_center, car):
                blocked_by_car = True
                break
        if blocked_by_car:
            continue

        v = phi_smoke[ny][nx]
        if v >= 1e9:
            continue

        # simple memory – we avoid returning to recently visited cells
        if agent.recent_cells and (nx, ny) in agent.recent_cells:
            v += config.MEMORY_PENALTY

        if v < best_val or best_dir is None:
            best_val = v
            best_dir = Vector(dx, dy)

    if best_dir is None:
        # no reasonable neighbor found – fallback to direction towards exit
        return direct_dir

    return best_dir.normalize()


def compute_herding_direction(agent: Agent, neighbours: List[Agent]) -> Vector:
    if not neighbours:
        return Vector()
    centre = Vector()
    count = 0
    for other in neighbours:
        if other.health <= 0.05:
            continue
        centre += other.pos
        count += 1
    if count == 0:
        return Vector()
    centre /= count
    v = centre - agent.pos
    if v.length_squared() < 1e-5:
        return Vector()
    return v.normalize()


def compute_wall_follow_direction(agent: Agent,
                                  walls: List[WallSegment],
                                  cars: List[Car]) -> Vector:
    """
    Direction of "sliding" along the nearest obstacle:
    both a regular tunnel wall and abandoned / stationary cars.
    Thanks to this, pedestrians do not try to push through a car,
    but go around it along its side.
    """
    closest_start = None
    closest_end = None
    min_dist = 0.7

    # 1) Real tunnel walls
    for w in walls:
        d = distance_point_to_segment(agent.pos, w.start, w.end)
        if d < min_dist:
            min_dist = d
            closest_start = w.start
            closest_end = w.end

    # 2) Abandoned / stationary cars as "mini-walls"
    for car in cars:
        if car.state == "gone":
            continue
        # A moving car is not a static obstacle to walk around – we react to it
        # with forces and collisions in the force-based model.
        if car.state != "abandoned" and car.speed > 0.5:
            continue

        half_len = config.CAR_LENGTH * 0.5 + 0.1
        half_wid = config.CAR_WIDTH * 0.5 + 0.1
        cx, cy = car.position.x, car.position.y

        # choose the side closer to the agent (top or bottom)
        if agent.pos.y <= cy:
            # top edge of the car
            p1 = Vector(cx - half_len, cy - half_wid)
            p2 = Vector(cx + half_len, cy - half_wid)
        else:
            # bottom edge of the car
            p1 = Vector(cx - half_len, cy + half_wid)
            p2 = Vector(cx + half_len, cy + half_wid)

        d = distance_point_to_segment(agent.pos, p1, p2)
        if d < min_dist:
            min_dist = d
            closest_start = p1
            closest_end = p2

    if closest_start is None or closest_end is None:
        return Vector()

    wall_vec = closest_end - closest_start
    if wall_vec.length_squared() == 0:
        return Vector()

    tang = wall_vec.normalize()
    # use the previous direction as a "preference" of orientation,
    # so we do not walk along the obstacle in the opposite direction
    # when we already have a clearly defined goal
    if agent.desired_dir.length_squared() > 0 and agent.desired_dir.dot(tang) < 0:
        tang = -tang
    return tang


def compute_passing_direction(agent: Agent, neighbours: List[Agent]) -> Vector:
    if not neighbours:
        return Vector()
    goal = agent.desired_dir
    if goal.length_squared() < 1e-6:
        return Vector()
    best = Vector()
    for other in neighbours:
        rel = other.pos - agent.pos
        dist = rel.length()
        if dist < 1e-6:
            continue
        dir_to = rel / dist
        frontness = goal.dot(dir_to)
        if frontness < 0.5:
            continue
        if dist > 3.0:
            continue
        if other.velocity.length() >= agent.velocity.length() + 0.1:
            continue
        side = Vector(-goal.y, goal.x)
        if random.random() < 0.5:
            side = -side
        best += side
    if best.length_squared() < 1e-6:
        return Vector()
    return best.normalize()


def compute_walkway_bias_direction(agent: Agent) -> Vector:
    if agent.pos.y > config.WALKWAY_HEIGHT and agent.pos.y < config.ROAD_Y_MAX + 1.0:
        return Vector(0, -1)
    return Vector()


def compute_unstuck_direction(agent: Agent, phi_smoke):
    if phi_smoke is None:
        return Vector()
    gx, gy = world_to_grid(agent.pos)
    h = config.GRID_H
    w = config.GRID_W
    if not (0 <= gx < w and 0 <= gy < h):
        return Vector()
    best = None
    best_val = None
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx = gx + dx
            ny = gy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            v = phi_smoke[ny][nx]
            if v >= 1e9:
                continue
            if best is None or v < best_val:
                best_val = v
                best = Vector(dx, dy)
    if best is None:
        return Vector()
    return best.normalize()


def update_agent_behaviour(agents: List[Agent],
                           exits: List[Exit],
                           walls: List[WallSegment],
                           phi_dist,
                           phi_smoke,
                           smoke_grid,
                           cars: List[Car],
                           dt: float):
    for ag in agents:
        if not hasattr(ag, "stuck_time"):
            ag.stuck_time = 0.0
        if not hasattr(ag, "recent_cells"):
            ag.recent_cells = []

    neighbour_radius = 3.0
    neighbours: List[List[Agent]] = []
    for i, ag in enumerate(agents):
        local = []
        for j, other in enumerate(agents):
            if i == j:
                continue
            if other.health <= 0.05:
                continue
            rel = other.pos - ag.pos
            if rel.length() <= neighbour_radius:
                local.append(other)
        neighbours.append(local)

    for i, ag in enumerate(agents):
        if ag.fallen or ag.health <= 0.05:
            ag.desired_dir = Vector()
            ag.stuck_time = 0.0
            continue

        if ag.velocity.length_squared() < 0.02:
            ag.stuck_time += dt
        else:
            ag.stuck_time = 0.0

        smoke_here = sample_smoke(smoke_grid, ag.pos)
        goal_dir = choose_goal_direction(ag, exits, walls, phi_dist, phi_smoke, smoke_grid, cars)
        herd_dir = compute_herding_direction(ag, neighbours[i])
        wall_dir = compute_wall_follow_direction(ag, walls, cars)
        pass_dir = compute_passing_direction(ag, neighbours[i])
        walk_dir = compute_walkway_bias_direction(ag)

        combined = goal_dir
        if herd_dir.length_squared() > 0:
            combined += config.HERDING_WEIGHT * herd_dir
        if wall_dir.length_squared() > 0:
            combined += config.WALL_FOLLOW_WEIGHT * wall_dir
        if pass_dir.length_squared() > 0:
            combined += config.PASSING_WEIGHT * pass_dir
        if walk_dir.length_squared() > 0:
            combined += config.WALKWAY_BIAS_WEIGHT * walk_dir

        if ag.stuck_time > 1.0:
            unstuck = compute_unstuck_direction(ag, phi_smoke)
            if unstuck.length_squared() > 0:
                combined += config.UNSTUCK_WEIGHT * unstuck

        if combined.length_squared() < 1e-6:
            ag.desired_dir = Vector()
        else:
            ag.desired_dir = combined.normalize()

        base_speed = ag.base_speed
        if smoke_here > 0:
            sf = speed_factor_from_cs(smoke_here * config.CS_FACTOR)
            base_speed *= sf

        ag.desired_speed = base_speed


def compute_forces_and_integrate(agents: List[Agent],
                                 walls: List[WallSegment],
                                 exits: List[Exit],
                                 smoke_grid,
                                 cars: List[Car],
                                 fires: List[FireSource],
                                 dt: float):
    # --- SAFE INITIALIZATION OF NEW AGENTS ---
    # (e.g., those who have just exited cars)
    for ag in agents:
        if not hasattr(ag, "desired_dir"):
            ag.desired_dir = Vector()
        if not hasattr(ag, "desired_speed"):
            base = getattr(ag, "base_speed", 1.3)
            ag.desired_speed = base

    n = len(agents)
    forces = [Vector() for _ in range(n)]
    compression = [0.0 for _ in range(n)]

    # ======== 1. "I WANT TO GO TO THE GOAL" FORCE (DRIVING FORCE) ========
    for i, ag in enumerate(agents):
        if ag.health <= 0.05:
            continue
        if ag.desired_dir.length_squared() == 0:
            continue
        v0 = ag.desired_speed * ag.desired_dir
        tau = 0.5  # consistent with typical tau ~0.5 s values in the literature
        f = ag.mass * (v0 - ag.velocity) / tau
        forces[i] += f

    # ======== 2. WALLS (INCLUDING TUNNEL EDGES) ========
    for i, ag in enumerate(agents):
        if ag.health <= 0.05:
            continue
        for w in walls:
            d = distance_point_to_segment(ag.pos, w.start, w.end)
            if d > 0.6:
                continue

            wall_vec = w.end - w.start
            if wall_vec.length_squared() == 0:
                continue

            proj = ((ag.pos - w.start).dot(wall_vec) / wall_vec.length_squared())
            proj = max(0.0, min(1.0, proj))
            closest = w.start + proj * wall_vec

            n_vec = ag.pos - closest
            dist = n_vec.length()
            if dist < 1e-6:
                n_hat = Vector(1, 0)
            else:
                n_hat = n_vec / dist

            Rij = ag.radius + 0.1
            comfort_R = Rij + 0.05

            f_social = Vector()
            f_body = Vector()
            f_tang = Vector()
            comp_val = 0.0

            # "soft" repulsion from the wall
            if dist < comfort_R:
                f_social = config.A_REP * math.exp((comfort_R - dist) / config.B_REP) * n_hat

            # physical contact (compression) + sliding friction
            if dist < Rij:
                overlap = Rij - dist
                f_body = config.K_BODY * overlap * n_hat
                t_hat = Vector(-n_hat.y, n_hat.x)
                tang_vel = ag.velocity.dot(t_hat)
                f_tang = -config.K_TANG * overlap * tang_vel * t_hat
                comp_val = config.K_BODY * overlap

            forces[i] += f_social + f_body + f_tang
            compression[i] += comp_val

    # ======== 3. PEDESTRIAN–PEDESTRIAN INTERACTIONS (SOCIAL + BODY + FRICTION) ========
    for i, ai in enumerate(agents):
        if ai.health <= 0.05:
            continue

        for j in range(i + 1, n):
            aj = agents[j]
            if aj.health <= 0.05:
                continue

            rij_vec = ai.pos - aj.pos
            dist = rij_vec.length()
            if dist < 1e-6:
                n_hat = Vector(1, 0)
            else:
                n_hat = rij_vec / dist

            Rij = ai.radius + aj.radius
            comfort_R = Rij + 0.02

            f_social = Vector()
            f_body = Vector()
            f_tang = Vector()
            comp_val = 0.0

            # social repulsion (A,B parameters based on Helbing)
            if dist < comfort_R:
                f_social = config.A_REP * math.exp((comfort_R - dist) / config.B_REP) * n_hat

            # physical contact and friction – modelling crowd pressure
            if dist < Rij:
                overlap = Rij - dist
                f_body = config.K_BODY * overlap * n_hat

                t_hat = Vector(-n_hat.y, n_hat.x)
                tang_vel = (ai.velocity - aj.velocity).dot(t_hat)
                f_tang = -config.K_TANG * overlap * tang_vel * t_hat

                comp_val = config.K_BODY * overlap

            f_tot = f_social + f_body + f_tang

            # slight damping so they do not bounce like balls
            max_force = getattr(config, "MAX_SOCIAL_FORCE", 250.0)
            if f_tot.length() > max_force:
                f_tot = f_tot * (max_force / f_tot.length())

            forces[i] += f_tot
            forces[j] -= f_tot
            compression[i] += comp_val
            compression[j] += comp_val

    # ======== 4. CARS – AS OBSTACLES OF "WALL" TYPE ========
    for i, ag in enumerate(agents):
        if ag.health <= 0.05:
            continue

        for car in cars:
            if car.state == "gone":
                continue

            half_len = config.CAR_LENGTH * 0.5
            half_wid = config.CAR_WIDTH * 0.5
            cx, cy = car.position.x, car.position.y

            dx = max(abs(ag.pos.x - cx) - half_len, 0.0)
            dy = max(abs(ag.pos.y - cy) - half_wid, 0.0)
            dist_edge = math.hypot(dx, dy)
            if dist_edge > 0.7:
                continue

            # approximation: force from the car center
            n_vec = ag.pos - car.position
            dist = n_vec.length()
            if dist < 1e-6:
                n_hat = Vector(1, 0)
            else:
                n_hat = n_vec.normalize()

            Rij = ag.radius + 0.3
            comfort_R = Rij + 0.05

            f_social = Vector()
            f_body = Vector()
            f_tang = Vector()
            comp = 0.0

            if dist < comfort_R:
                f_social = config.A_REP * math.exp((comfort_R - dist) / config.B_REP) * n_hat
            if dist < Rij:
                overlap = Rij - dist
                f_body = config.K_BODY * overlap * n_hat
                t_hat = Vector(-n_hat.y, n_hat.x)
                tang_vel = ag.velocity.dot(t_hat)
                f_tang = -config.K_TANG * overlap * tang_vel * t_hat
                comp = config.K_BODY * overlap

            # moving car -> weaker interaction (the rest is done by car–pedestrian collision)
            if car.state == "driving" and car.speed > 0.5:
                f_c = 0.4 * (f_social + f_body + f_tang)
                comp *= 0.4
            else:
                f_c = f_social + f_body + f_tang

            # if the agent stands near a car for a long time, we weaken the "press",
            # so that it is easier for them to move sideways (combined with wall_follow)
            if getattr(ag, "stuck_time", 0.0) > 1.0:
                f_c *= 0.3
                comp *= 0.3

            forces[i] += f_c
            compression[i] += comp

    # ======== 5. FIRE ========
    FIRE_REPULSION = getattr(config, "FIRE_REPULSION", 40.0)

    for i, ag in enumerate(agents):
        if ag.health <= 0.05:
            continue
        for fire in fires:
            rel = ag.pos - fire.position
            dist = rel.length()
            if dist > 10.0:
                continue
            if dist < 1e-6:
                n_hat = Vector(1, 0)
            else:
                n_hat = rel / dist
            f = FIRE_REPULSION * math.exp(-dist / 3.0) * n_hat
            forces[i] += f

    # ======== 6. CROWD PRESSURE → ADDITIONAL "PUSHING" TOWARDS GOAL ========
    PRESSURE_PUSH_FACTOR = getattr(config, "PRESSURE_PUSH_FACTOR", 8e-4)
    PRESSURE_THRESHOLD = getattr(config, "PRESSURE_THRESHOLD", 50.0)

    for i, ag in enumerate(agents):
        if ag.health <= 0.05:
            continue
        if ag.desired_dir.length_squared() == 0:
            continue

        # high compression means others are really pressing (crowding)
        if compression[i] > PRESSURE_THRESHOLD:
            excess = compression[i] - PRESSURE_THRESHOLD
            push = PRESSURE_PUSH_FACTOR * excess * ag.desired_dir
            forces[i] += push

    # ======== 7. MOTION INTEGRATION ========
    for i, ag in enumerate(agents):
        if ag.health <= 0.05:
            continue

        acc = forces[i] / ag.mass
        ag.velocity += acc * dt

        # speed limit -> no non-physical "shots"
        speed = ag.velocity.length()
        max_speed = 5.0
        if speed > max_speed:
            ag.velocity = ag.velocity * (max_speed / speed)

        ag.pos += ag.velocity * dt

        # tunnel walls – hard limits
        if ag.pos.y < 0:
            ag.pos.y = 0
            ag.velocity.y = max(0.0, ag.velocity.y)
        if ag.pos.y > config.WORLD_HEIGHT:
            ag.pos.y = config.WORLD_HEIGHT
            ag.velocity.y = min(0.0, ag.velocity.y)

        # health under the influence of smoke
        cs = sample_smoke(smoke_grid, ag.pos) * config.CS_FACTOR
        if cs > 0.5:
            dmg = (cs - 0.5) * dt * 0.05
            ag.health = max(0.0, ag.health - dmg)
            if ag.health <= 0.05:
                ag.fallen = True
                ag.fallen_time_left = 999.0

        # memory of recent cells (to avoid walking in circles)
        gx, gy = world_to_grid(ag.pos)
        if 0 <= gx < config.GRID_W and 0 <= gy < config.GRID_H:
            cell = (gx, gy)
            if not hasattr(ag, "recent_cells"):
                ag.recent_cells = []
            if not ag.recent_cells or ag.recent_cells[-1] != cell:
                ag.recent_cells.append(cell)
                if len(ag.recent_cells) > config.MEMORY_LEN:
                    ag.recent_cells.pop(0)
