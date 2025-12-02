from typing import Optional, List
import math
import pygame

import config
from models import Vector, Agent, Car, WallSegment, Exit, FireSource, SmokeVent
from geometry import world_to_screen, screen_to_world
from smoke import sample_smoke
from cars import car_visibility_distance, ped_visibility_distance


def draw_grid(surface, camera_offset, camera_zoom):
    color = (40, 40, 40)
    step = 50.0
    x = 0.0
    while x <= config.WORLD_WIDTH:
        p1 = world_to_screen(Vector(x, 0), camera_offset, camera_zoom)
        p2 = world_to_screen(Vector(x, config.WORLD_HEIGHT), camera_offset, camera_zoom)
        pygame.draw.line(surface, color, p1, p2, 1)
        x += step
    y = 0.0
    while y <= config.WORLD_HEIGHT:
        p1 = world_to_screen(Vector(0, y), camera_offset, camera_zoom)
        p2 = world_to_screen(Vector(config.WORLD_WIDTH, y), camera_offset, camera_zoom)
        pygame.draw.line(surface, color, p1, p2, 1)
        y += step


def draw_walkway_and_road(surface, camera_offset, camera_zoom):
    p1 = world_to_screen(Vector(0, 0), camera_offset, camera_zoom)
    p2 = world_to_screen(Vector(config.WORLD_WIDTH, config.WALKWAY_HEIGHT), camera_offset, camera_zoom)
    rect = pygame.Rect(p1[0], p1[1], p2[0] - p1[0], p2[1] - p1[1])
    pygame.draw.rect(surface, (80, 80, 120), rect)
    rp1 = world_to_screen(Vector(0, config.ROAD_Y_MIN), camera_offset, camera_zoom)
    rp2 = world_to_screen(Vector(config.WORLD_WIDTH, config.ROAD_Y_MAX), camera_offset, camera_zoom)
    rrect = pygame.Rect(rp1[0], rp1[1], rp2[0] - rp1[0], rp2[1] - rp1[1])
    pygame.draw.rect(surface, (30, 30, 30), rrect)


def draw_lane_markings(surface, camera_offset, camera_zoom):
    lines = []
    lines.append((config.WALKWAY_HEIGHT, "solid", (255, 255, 255)))
    for i in range(1, config.TOTAL_LANES):
        y = config.ROAD_Y_MIN + i * config.LANE_WIDTH
        if i == config.NUM_LANES_PER_DIR:
            lines.append((y, "solid", (255, 210, 0)))
        else:
            lines.append((y, "dashed", (220, 220, 220)))
    lines.append((config.ROAD_Y_MAX, "solid", (255, 255, 255)))
    for y, style, color in lines:
        p1 = world_to_screen(Vector(0, y), camera_offset, camera_zoom)
        p2 = world_to_screen(Vector(config.WORLD_WIDTH, y), camera_offset, camera_zoom)
        if style == "solid":
            pygame.draw.line(surface, color, p1, p2, 2)
        else:
            dash_len = 25
            gap = 20
            x = p1[0]
            while x < p2[0]:
                end_x = min(x + dash_len, p2[0])
                pygame.draw.line(surface, color, (x, p1[1]), (end_x, p2[1]), 2)
                x += dash_len + gap

def draw_heatmap(surface,
                 heatmap_grid,
                 camera_offset,
                 camera_zoom,
                 evacuation_finished: bool):
    """
    Crowd Density heatmap
    """
    if not heatmap_grid:
        return

    h = len(heatmap_grid)
    w = len(heatmap_grid[0]) if h > 0 else 0
    if w == 0:
        return

    max_val = 0.0
    for row in heatmap_grid:
        if row:
            mv = max(row)
            if mv > max_val:
                max_val = mv
    if max_val <= 0.0:
        return

    overlay = pygame.Surface((config.SCREEN_W, config.SCREEN_H), pygame.SRCALPHA)
    size = int(config.GRID_RES * config.BASE_SCALE * camera_zoom) + 1
    max_alpha = 200 if evacuation_finished else 100

    for gy in range(h):
        wy = gy * config.GRID_RES
        for gx in range(w):
            v = heatmap_grid[gy][gx]
            if v <= 0.01 * max_val:
                continue
            t = min(1.0, v / max_val)  # 0..1
            # scale: from yellow (small crowd) to red (large crowd)
            r = 255
            g = int(255 * (1.0 - 0.8 * t))
            b = 0
            alpha = int(max_alpha * t)

            wx = gx * config.GRID_RES
            sx, sy = world_to_screen(Vector(wx, wy), camera_offset, camera_zoom)
            if sx > config.SCREEN_W or sy > config.SCREEN_H or sx + size < 0 or sy + size < 0:
                continue
            rect = pygame.Rect(sx, sy, size, size)
            pygame.draw.rect(overlay, (r, g, b, alpha), rect)

    surface.blit(overlay, (0, 0))


def draw_smoke(surface, smoke_grid, camera_offset, camera_zoom):
    h = config.GRID_H
    w = config.GRID_W
    overlay = pygame.Surface((config.SCREEN_W, config.SCREEN_H), pygame.SRCALPHA)
    size = int(config.GRID_RES * config.BASE_SCALE * camera_zoom) + 1
    gray = 160
    for gy in range(h):
        wy = gy * config.GRID_RES
        for gx in range(w):
            val = smoke_grid[gy][gx]
            if val <= 0.01:
                continue
            alpha = int(30 + 220 * min(1.0, (val / config.SMOKE_MAX) ** 0.7))
            wx = gx * config.GRID_RES
            sx, sy = world_to_screen(Vector(wx, wy), camera_offset, camera_zoom)
            if sx > config.SCREEN_W or sy > config.SCREEN_H or sx + size < 0 or sy + size < 0:
                continue
            rect = pygame.Rect(sx, sy, size, size)
            pygame.draw.rect(overlay, (gray, gray, gray, alpha), rect)
    surface.blit(overlay, (0, 0))


def draw_walls(surface, walls: List[WallSegment], camera_offset, camera_zoom):
    for w in walls:
        p1 = world_to_screen(w.start, camera_offset, camera_zoom)
        p2 = world_to_screen(w.end, camera_offset, camera_zoom)
        pygame.draw.line(surface, (220, 220, 220), p1, p2, 3)


def draw_exits(surface, exits: List[Exit], camera_offset, camera_zoom):
    for ex in exits:
        p = world_to_screen(ex.position, camera_offset, camera_zoom)
        size = int(ex.width * config.BASE_SCALE * camera_zoom)
        rect = pygame.Rect(p[0] - size // 2, p[1] - size // 2, size, size)
        pygame.draw.rect(surface, (0, 200, 0), rect)


def draw_fires(surface, fires: List[FireSource], camera_offset, camera_zoom):
    for fire in fires:
        p = world_to_screen(fire.position, camera_offset, camera_zoom)
        r = int(0.7 * config.BASE_SCALE * camera_zoom)
        pygame.draw.circle(surface, (255, 140, 0), p, r)

def draw_vents(surface,
               vents: List[SmokeVent],
               camera_offset,
               camera_zoom):
    """Smoke extractors."""
    for vent in vents:
        center = world_to_screen(vent.position, camera_offset, camera_zoom)
        r = int(vent.radius * 0.2 * config.BASE_SCALE * camera_zoom)
        if r < 4:
            r = 4
        pygame.draw.circle(surface, (80, 160, 255), center, r, 2)
        pygame.draw.line(surface, (80, 160, 255),
                         (center[0] - r//2, center[1]),
                         (center[0] + r//2, center[1]), 2)
        pygame.draw.line(surface, (80, 160, 255),
                         (center[0], center[1] - r//2),
                         (center[0], center[1] + r//2), 2)



def draw_agents(surface, agents: List[Agent], camera_offset, camera_zoom):
    for ag in agents:
        p = world_to_screen(ag.pos, camera_offset, camera_zoom)
        r = max(2, int(ag.radius * config.BASE_SCALE * camera_zoom))
        pygame.draw.circle(surface, ag.color(), p, r)


def draw_cars(surface, cars: List[Car], camera_offset, camera_zoom):
    for car in cars:
        if car.state == "gone":
            continue
        if car.position.x < -config.SPAWN_MARGIN or car.position.x > config.WORLD_WIDTH + config.SPAWN_MARGIN:
            continue

        center = world_to_screen(car.position, camera_offset, camera_zoom)
        length = int(config.CAR_LENGTH * config.BASE_SCALE * camera_zoom)
        width = int(config.CAR_WIDTH * config.BASE_SCALE * camera_zoom)
        if length < 2 or width < 2:
            continue

        base_surf = pygame.Surface((length, width), pygame.SRCALPHA)

        if car.state == "driving":
            body_color = (80, 160, 255)
        else:
            body_color = (120, 120, 120)

        pygame.draw.rect(
            base_surf,
            body_color,
            pygame.Rect(0, 0, length, width),
            border_radius=max(1, width // 3),
        )

        front_x = length - 4
        rear_x = 4
        y1 = int(width * 0.33)
        y2 = int(width * 0.67)

        fx = front_x
        rx = rear_x

        headlight_r = max(1, width // 8)
        taillight_r = max(1, width // 9)

        pygame.draw.circle(base_surf, (255, 255, 220), (fx, y1), headlight_r)
        pygame.draw.circle(base_surf, (255, 255, 220), (fx, y2), headlight_r)

        pygame.draw.circle(base_surf, (220, 40, 40), (rx, y1), taillight_r)
        pygame.draw.circle(base_surf, (220, 40, 40), (rx, y2), taillight_r)

        lane_heading = 0.0 if car.direction > 0 else math.pi
        heading = lane_heading + car.angle
        angle_deg = -math.degrees(heading)

        rotated = pygame.transform.rotate(base_surf, angle_deg)
        rect = rotated.get_rect(center=center)
        surface.blit(rotated, rect.topleft)


def find_hovered(agents: List[Agent],
                 cars: List[Car],
                 camera_offset,
                 camera_zoom):
    mx, my = pygame.mouse.get_pos()
    world = screen_to_world(mx, my, camera_offset, camera_zoom)
    hovered_agent = None
    hovered_car = None
    min_d2_agent = 0.6 ** 2
    for ag in agents:
        d2 = (ag.pos - world).length_squared()
        if d2 < min_d2_agent:
            min_d2_agent = d2
            hovered_agent = ag
    min_d2_car = float("inf")
    for car in cars:
        if car.state == "gone":
            continue
        dx = world.x - car.position.x
        dy = world.y - car.position.y
        if abs(dx) <= config.CAR_LENGTH * 0.5 and abs(dy) <= config.CAR_WIDTH * 0.5:
            d2 = dx * dx + dy * dy
            if d2 < min_d2_car:
                min_d2_car = d2
                hovered_car = car
    return hovered_agent, hovered_car


def draw_fov(surface,
             cars: List[Car],
             hovered_agent: Optional[Agent],
             smoke_grid,
             camera_offset,
             camera_zoom,
             lights_on: bool,
             time_ms: int):
    """
    Visibility cone (FOV):
    """
    overlay = pygame.Surface((config.SCREEN_W, config.SCREEN_H), pygame.SRCALPHA)
    pulse = 0.5 + 0.5 * math.sin(time_ms * 0.004)
    ped_alpha_base = int(40 + 80 * pulse)

    # Pedestrian FOV
    if hovered_agent is not None and hovered_agent.health > 0.05:
        cs = sample_smoke(smoke_grid, hovered_agent.pos) * config.CS_FACTOR
        vis = ped_visibility_distance(cs, lights_on, hovered_agent.vision_factor)
        if vis > 2.0:
            center_dir = hovered_agent.desired_dir
            if center_dir.length_squared() == 0 and hovered_agent.last_desired_dir.length_squared() > 0:
                center_dir = hovered_agent.last_desired_dir
            if center_dir.length_squared() == 0:
                center_dir = Vector(1, 0)
            center_dir = center_dir.normalize()
            base_ang = math.atan2(center_dir.y, center_dir.x)
            half_angle = math.radians(config.PED_FOV_HALF_ANGLE_DEG)
            steps = 10
            apex = hovered_agent.pos
            points = [world_to_screen(apex, camera_offset, camera_zoom)]
            for k in range(steps + 1):
                t = -half_angle + (2 * half_angle) * k / steps
                ang = base_ang + t
                dir_vec = Vector(math.cos(ang), math.sin(ang))
                end_world = apex + dir_vec * vis
                points.append(world_to_screen(end_world, camera_offset, camera_zoom))
            pygame.draw.polygon(overlay, (0, 220, 120, ped_alpha_base), points)

    surface.blit(overlay, (0, 0))

def draw_density_heatmap(surface,
                         density_grid,
                         camera_offset,
                         camera_zoom):
    if not density_grid:
        return

    h = len(density_grid)
    w = len(density_grid[0])

    max_val = 0.0
    for row in density_grid:
        row_max = max(row) if row else 0.0
        if row_max > max_val:
            max_val = row_max

    if max_val <= 0.0:
        return

    overlay = pygame.Surface((config.SCREEN_W, config.SCREEN_H), pygame.SRCALPHA)

    for gy in range(h):
        for gx in range(w):
            v = density_grid[gy][gx]
            if v <= 0.0:
                continue
            intensity = v / max_val  # 0..1
            alpha = int(40 + 200 * intensity)
            color = (255, 80, 0, alpha)

            x1 = gx * config.GRID_RES
            y1 = gy * config.GRID_RES
            x2 = x1 + config.GRID_RES
            y2 = y1 + config.GRID_RES

            p1 = world_to_screen(Vector(x1, y1), camera_offset, camera_zoom)
            p2 = world_to_screen(Vector(x2, y2), camera_offset, camera_zoom)

            rect = pygame.Rect(
                min(p1[0], p2[0]),
                min(p1[1], p2[1]),
                abs(p2[0] - p1[0]),
                abs(p2[1] - p1[1]),
            )
            pygame.draw.rect(overlay, color, rect)

    surface.blit(overlay, (0, 0))


def draw_ui(surface,
            mode: str,
            running: bool,
            evacuation_started: bool,
            camera_zoom: float,
            lights_on: bool,
            num_agents: int,
            num_cars: int,
            hovered_agent: Optional[Agent],
            hovered_car: Optional[Car]):
    font = pygame.font.SysFont("consolas", 18)
    lines = [
        f"Mode: {mode}  (1=agents,2=walls,3=exits,4=fire,5=smoke extractors)",
        "LMB=put, RMB=pan, scroll=zoom, SPACE=start/pause, E=evacuation, L=tunnel lights",
        "S=summary/show heatmap",
        f"Simulation: {'WORKING' if running else 'PAUSE'}   Evacuation: {'YES' if evacuation_started else 'NO'}",
        f"Tunnel lights: {'ON' if lights_on else 'OFF'}",
        f"Zoom: {camera_zoom:.2f}x   Agents: {num_agents}   Cars: {num_cars}",
    ]

    if hovered_agent is not None:
        speed = hovered_agent.velocity.length()
        lines.append("--- Agent under cursor ---")
        lines.append(f"pos=({hovered_agent.pos.x:.1f},{hovered_agent.pos.y:.1f})  v={speed:.2f} m/s")
        lines.append(f"health={hovered_agent.health:.2f}  stuck={hovered_agent.stuck_time:.1f}s  fallen={hovered_agent.fallen}")
    if hovered_car is not None:
        v_kmh = hovered_car.speed * 3.6
        dir_str = "→" if hovered_car.direction > 0 else "←"
        lines.append("--- Car under cursor ---")
        lines.append(f"lane={hovered_car.lane_index} dir={dir_str}  v={v_kmh:.1f} km/h")
        lines.append(f"state={hovered_car.state}  hazard={hovered_car.hazard:.2f}  coll={hovered_car.collision_mode}")
        lines.append(f"occupants={hovered_car.occupants}  spawned_peds={hovered_car.has_spawned_agents}")

    y = 5
    for line in lines:
        surf = font.render(line, True, (240, 240, 240))
        surface.blit(surf, (5, y))
        y += 20

def draw_evac_summary(surface,
                      escaped_total: int,
                      agents: List[Agent],
                      evac_start_time: Optional[float],
                      evac_end_time: Optional[float]):
    """
    Evacuation summary overlay – displayed after the simulation is complete.
    """
    if evac_end_time is None:
        return

    dead = sum(1 for ag in agents if ag.health <= 0.05)
    alive_inside = sum(1 for ag in agents if ag.health > 0.05)
    total = escaped_total + dead + alive_inside

    if evac_start_time is None:
        duration = evac_end_time
    else:
        duration = max(0.0, evac_end_time - evac_start_time)

    font = pygame.font.SysFont("consolas", 18)
    big_font = pygame.font.SysFont("consolas", 22, bold=True)

    lines = [
        "EVACUATION SUMMARY",
        f"Agents number: {total}",
        f"Escaped: {escaped_total}",
        f"Not escaped: {dead + alive_inside}",
        f"Time of last event (escape/death): {evac_end_time:.1f} s",
    ]
    if evac_start_time is not None:
        lines.append(f"Duration of the evacuation: {duration:.1f} s")

    width = 380
    height = 30 + 24 * len(lines)
    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    panel.fill((10, 10, 10, 220))

    y = 8
    for idx, text in enumerate(lines):
        f = big_font if idx == 0 else font
        surf = f.render(text, True, (240, 240, 240))
        panel.blit(surf, (10, y))
        y += 24

    surface.blit(panel, (config.SCREEN_W - width - 20, 20))
