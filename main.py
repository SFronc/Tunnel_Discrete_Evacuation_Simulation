import sys
import random

import pygame

import config
from models import Agent, WallSegment, Exit, FireSource, Vector, SmokeVent
from smoke import create_smoke_grid, update_smoke, compute_potential_fields
from agents import update_agent_behaviour, compute_forces_and_integrate
from cars import define_lanes, spawn_cars, update_cars
from rendering import (
    draw_walkway_and_road,
    draw_grid,
    draw_smoke,
    draw_lane_markings,
    draw_walls,
    draw_exits,
    draw_fires,
    draw_cars,
    draw_agents,
    find_hovered,
    draw_fov,
    draw_ui,
    draw_heatmap,
    draw_evac_summary,
    draw_density_heatmap, draw_vents
)
from geometry import screen_to_world, world_to_grid


def prompt_vent_params(screen, clock):
    """A simple window for entering smoke extractor params"""
    font_title = pygame.font.SysFont(None, 32)
    font = pygame.font.SysFont(None, 24)

    cap_default = getattr(config, "VENT_DEFAULT_CAPACITY", 1.5)
    rad_default = getattr(config, "VENT_DEFAULT_RADIUS", 20.0)

    fields = [
        {
            "name": "capacity",
            "label": "Efficiency (smoke units / s)",
            "value": f"{cap_default:.2f}",
        },
        {
            "name": "radius",
            "label": "Range of action [m]",
            "value": f"{rad_default:.1f}",
        },
    ]
    selected = 0

    def draw_dialog():
        overlay = pygame.Surface((config.SCREEN_W, config.SCREEN_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        screen.blit(overlay, (0, 0))

        w, h = 600, 220
        rect = pygame.Rect((config.SCREEN_W - w)//2, (config.SCREEN_H - h)//2, w, h)
        pygame.draw.rect(screen, (30, 30, 30), rect)
        pygame.draw.rect(screen, (200, 200, 200), rect, 2)

        title = font_title.render("Sim", True, (240, 240, 240))
        screen.blit(title, (rect.x + 20, rect.y + 15))

        y = rect.y + 60
        for i, f in enumerate(fields):
            is_sel = (i == selected)
            label = f["label"]
            val = f["value"]
            txt = f"{label}: {val}"
            color = (255, 230, 120) if is_sel else (220, 220, 220)
            surf = font.render(txt, True, color)
            screen.blit(surf, (rect.x + 30, y))
            y += 35

        hint = font.render("ENTER=save, ESC=cancel, arrows change field, numbers/Backspace edit", True, (180, 180, 180))
        screen.blit(hint, (rect.x + 20, rect.y + h - 40))

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    try:
                        cap_val = float(fields[0]["value"].replace(",", ".") or cap_default)
                    except ValueError:
                        cap_val = cap_default
                    try:
                        rad_val = float(fields[1]["value"].replace(",", ".") or rad_default)
                    except ValueError:
                        rad_val = rad_default
                    return {"capacity": cap_val, "radius": rad_val}
                elif event.key == pygame.K_UP:
                    selected = (selected - 1) % len(fields)
                elif event.key == pygame.K_DOWN:
                    selected = (selected + 1) % len(fields)
                elif event.key == pygame.K_BACKSPACE:
                    val = fields[selected]["value"]
                    fields[selected]["value"] = val[:-1]
                else:
                    if event.unicode and (event.unicode.isdigit() or event.unicode in ". ,"):
                        fields[selected]["value"] += event.unicode

        screen.fill((0, 0, 0))
        draw_dialog()
        pygame.display.flip()
        clock.tick(30)


def show_start_menu(screen, clock):
    font_title = pygame.font.SysFont(None, 40)
    font = pygame.font.SysFont(None, 26)

    # domyślna liczba wyjść – jak nie ma w config, to 3
    default_num_exits = getattr(config, "DEFAULT_NUM_EXITS", 3)

    params = [
        {
            "key": "car_spawn_per_min",
            "label": "Traffic intensity [cars/min]",
            "value": config.CAR_SPAWN_RATE * 60.0,
            "step": 5.0,
            "min": 0.0,
            "max": 200.0,
        },
        {
            "key": "komb_share",
            "label": "'Combination' drivers [%]",
            "value": config.KOMBINATOR_SHARE * 100.0,
            "step": 5.0,
            "min": 0.0,
            "max": 100.0,
        },
        {
            "key": "avg_speed",
            "label": "Average speed in tunnel [km/h]",
            "value": config.CAR_DESIRED_SPEED_MEAN * 3.6,
            "step": 5.0,
            "min": 10.0,
            "max": 130.0,
        },
        {
            "key": "speed_std",
            "label": "Speed dispersion (σ) [km/h]",
            "value": config.CAR_DESIRED_SPEED_STD * 3.6,
            "step": 2.0,
            "min": 0.0,
            "max": 40.0,
        },
        {
            "key": "num_exits",
            "label": "Num of exits in wall",
            "value": float(default_num_exits),
            "step": 1.0,
            "min": 1.0,
            "max": 10.0,
        },
        {
            "key": "wind_x",
            "label": "Wind VX [m/s] (+right, -left)",
            "value": getattr(config, "SMOKE_WIND_VX", 0.0),
            "step": 0.5,
            "min": -3.0,
            "max": 3.0,
        },
        {
            "key": "wind_y",
            "label": "Wind VY [m/s]",
            "value": getattr(config, "SMOKE_WIND_VY", 0.0),
            "step": 0.5,
            "min": -3.0,
            "max": 3.0,
        },
    ]

    selected = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit(0)
                elif event.key == pygame.K_UP:
                    selected = (selected - 1) % len(params)
                elif event.key == pygame.K_DOWN:
                    selected = (selected + 1) % len(params)
                elif event.key == pygame.K_LEFT:
                    p = params[selected]
                    p["value"] = max(p["min"], p["value"] - p["step"])
                elif event.key == pygame.K_RIGHT:
                    p = params[selected]
                    p["value"] = min(p["max"], p["value"] + p["step"])
                elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    # zastosuj ustawienia do configu + zwróć liczbę wyjść
                    result = {}
                    for p in params:
                        if p["key"] == "car_spawn_per_min":
                            config.CAR_SPAWN_RATE = p["value"] / 60.0
                        elif p["key"] == "komb_share":
                            config.KOMBINATOR_SHARE = p["value"] / 100.0
                        elif p["key"] == "avg_speed":
                            config.CAR_DESIRED_SPEED_MEAN = p["value"] / 3.6
                        elif p["key"] == "speed_std":
                            config.CAR_DESIRED_SPEED_STD = p["value"] / 3.6
                        elif p["key"] == "num_exits":
                            result["num_exits"] = int(round(p["value"]))
                        elif p["key"] == "wind_x":
                            config.SMOKE_WIND_VX = p["value"]
                        elif p["key"] == "wind_y":
                            config.SMOKE_WIND_VY = p["value"]
                    return result

        # RYSOWANIE MENU
        screen.fill((10, 10, 10))

        title_surf = font_title.render("Parametry symulacji tunelu", True, (230, 230, 230))
        screen.blit(title_surf, (40, 40))

        info_lines = [
            "Arrows UP/DOWN  – param choose",
            "Arrows LEFT/RIGHT – value change",
            "ENTER – start simulation",
            "ESC – exit",
        ]
        for i, txt in enumerate(info_lines):
            s = font.render(txt, True, (180, 180, 180))
            screen.blit(s, (40, 90 + i * 24))

        base_y = 200
        for i, p in enumerate(params):
            is_sel = (i == selected)
            label = p["label"]
            val = p["value"]
            if p["key"] in ("car_spawn_per_min", "komb_share", "num_exits"):
                txt_val = f"{val:.0f}"
            else:
                txt_val = f"{val:.1f}"
            text = f"{label}: {txt_val}"
            color = (255, 230, 120) if is_sel else (220, 220, 220)
            surf = font.render(text, True, color)
            screen.blit(surf, (60, base_y + i * 30))

        pygame.display.flip()
        clock.tick(30)


def main():
    pygame.init()
    screen = pygame.display.set_mode((config.SCREEN_W, config.SCREEN_H))
    pygame.display.set_caption("Tunel sim")
    clock = pygame.time.Clock()

    # start screen
    #show_start_menu(screen, clock)

    camera_offset = Vector(50.0, 80.0)
    camera_zoom = config.INITIAL_ZOOM
    panning = False
    pan_anchor = Vector()
    pan_offset_start = Vector()

    potential_recalc_dt = 0.2
    potential_timer = 0.0
    phi_dst = None
    phi_smoke = None

    menu_params = show_start_menu(screen, clock)

    agents = []
    walls = []
    exits = []
    fires = []
    vents = []
    smoke_grid = create_smoke_grid()
    phi_dist = None
    phi_smoke = None

    # crowd heatmap + sim stats
    heatmap_grid = [[0.0 for _ in range(config.GRID_W)] for _ in range(config.GRID_H)]
    sim_time = 0.0
    escaped_total = 0
    evacuation_finished = False
    evac_start_time = None
    evac_end_time = None


    # up and down wall
    walls.append(WallSegment(Vector(0, 0), Vector(config.WORLD_WIDTH, 0)))
    walls.append(WallSegment(Vector(0, config.WORLD_HEIGHT), Vector(config.WORLD_WIDTH, config.WORLD_HEIGHT)))

    num_side_exits = int(menu_params.get("num_side_exits", 3))
    side_exit_positions = []

    if num_side_exits <= 0:
        side_exit_positions = []
    elif num_side_exits == 3:
        side_exit_positions = [100.0, 300.0, 550.0]
    else:
        step = config.WORLD_WIDTH / (num_side_exits + 1)
        side_exit_positions = [step * (i + 1) for i in range(num_side_exits)]

    for x in side_exit_positions:
        exits.append(Exit(Vector(x, 1.0)))

    # tunnel exits / portals
    portal_y_positions = [
        1.0,
        config.ROAD_Y_MIN + config.LANE_WIDTH,
        config.ROAD_Y_MIN + 3 * config.LANE_WIDTH / 2,
    ]
    for y in portal_y_positions:
        exits.append(Exit(Vector(1.0, y), width=4.0))
        exits.append(Exit(Vector(config.WORLD_WIDTH - 1.0, y), width=4.0))

    lanes = define_lanes()
    cars = []

    running = False
    evacuation_started = False
    mode = "agents"
    lights_on = config.LIGHTS_ON_DEFAULT

    # stats and sim clock
    sim_time = 0.0
    total_agents_created = 0
    agents_escaped = 0
    last_escape_time = 0.0
    show_summary = False

    density_grid = [[0.0 for _ in range(config.GRID_W)] for _ in range(config.GRID_H)]

    scheduled_events = []
    fire_time = menu_params.get("fire_time", -1)
    if fire_time is not None and fire_time >= 0:
        fire_pos = Vector(
            float(menu_params.get("fire_x", config.WORLD_WIDTH * 0.5)),
            float(menu_params.get("fire_y", config.ROAD_Y_MIN + config.LANE_WIDTH)),
        )
        scheduled_events.append(
            {
                "time": float(fire_time),
                "kind": "fire",
                "pos": fire_pos,
                "done": False,
            }
        )

    while True:
        dt_ms = clock.tick(60)
        dt = dt_ms / 1000.0
        if dt > 0.1:
            dt = 0.1

        if running and not evacuation_finished:
            # automatic start of evacuation after the appearance of fire/smoke
            if fires and not evacuation_started:
                evacuation_started = True
                if evac_start_time is None:
                    evac_start_time = sim_time
            if fires or vents:
                update_smoke(smoke_grid, fires, vents, dt)
            potential_timer += dt
            if potential_timer >= potential_recalc_dt or phi_dst is None or phi_smoke is None:
                phi_dist, phi_smoke = compute_potential_fields(exits, smoke_grid, walls, cars, fires)
                potential_timer = 0.0
            update_agent_behaviour(agents, exits, walls, phi_dist, phi_smoke, smoke_grid, cars, dt)
            spawn_cars(cars, lanes, dt, evacuation_started)
            update_cars(cars, lanes, dt, fires, smoke_grid, evacuation_started, agents, lights_on, walls)
            compute_forces_and_integrate(agents, walls, exits, smoke_grid, cars, fires, dt)

            for ag in agents:
                if ag.health <= 0.05:
                    continue
                gx, gy = world_to_grid(ag.pos)
                if 0 <= gx < config.GRID_W and 0 <= gy < config.GRID_H:
                    heatmap_grid[gy][gx] += dt

            filtered_agents = []
            escaped_this_frame = 0
            for ag in agents:
                at_exit = False
                if ag.health > 0.05:
                    for ex in exits:
                        if (ag.pos - ex.position).length() < ex.width * 0.7:
                            at_exit = True
                            break
                if at_exit:
                    escaped_this_frame += 1
                else:
                    filtered_agents.append(ag)
            agents = filtered_agents
            if escaped_this_frame > 0:
                escaped_total += escaped_this_frame

            alive_remaining = any(ag.health > 0.05 for ag in agents)
            total_agents_now = escaped_total + len(agents)

            if evacuation_started and not evacuation_finished and total_agents_now > 0 and not alive_remaining:
                evacuation_finished = True
                running = False
                evac_end_time = sim_time

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit(0)
                elif event.key == pygame.K_SPACE:
                    running = not running
                elif event.key == pygame.K_1:
                    mode = "agents"
                elif event.key == pygame.K_2:
                    mode = "walls"
                elif event.key == pygame.K_3:
                    mode = "exits"
                elif event.key == pygame.K_4:
                    mode = "fire"
                elif event.key == pygame.K_5:
                    mode = "vents"
                elif event.key == pygame.K_e:
                    if not evacuation_started:
                        evacuation_started = True
                        if evac_start_time is None:
                            evac_start_time = sim_time
                elif event.key == pygame.K_l:
                    lights_on = not lights_on
                elif event.key == pygame.K_s:
                    # switch to summary
                    show_summary = not show_summary
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    wx, wy = screen_to_world(
                        event.pos[0], event.pos[1], camera_offset, camera_zoom
                    )
                    pos = Vector(wx, wy)
                    if mode == "agents":
                        radius = max(
                            0.15,
                            random.gauss(
                                config.AGENT_RADIUS_MEAN, config.AGENT_RADIUS_STD
                            ),
                        )
                        base_speed = max(
                            0.8,
                            random.gauss(
                                config.DESIRED_SPEED_MEAN, config.DESIRED_SPEED_STD
                            ),
                        )
                        agents.append(
                            Agent(
                                pos=pos,
                                radius=radius,
                                mass=config.DEFAULT_MASS,
                                base_speed=base_speed,
                            )
                        )
                        total_agents_created += 1
                    elif mode == "walls":
                        p1 = Vector(pos.x, pos.y - 1.0)
                        p2 = Vector(pos.x, pos.y + 1.0)
                        walls.append(WallSegment(p1, p2))
                    elif mode == "exits":
                        exits.append(Exit(pos))
                    elif mode == "fire":
                        fires.append(FireSource(pos))
                        if not evacuation_started:
                            evacuation_started = True
                            if evac_start_time is None:
                                evac_start_time = sim_time
                    elif mode == "vents":
                        params = prompt_vent_params(screen, clock)
                        if params is not None:
                            cap = params["capacity"]
                            rad = params["radius"]
                            vents.append(SmokeVent(position=pos, capacity=cap, radius=rad))


                elif event.button == 3:
                    panning = True
                    pan_anchor = Vector(event.pos[0], event.pos[1])
                    pan_offset_start = camera_offset.copy()
                elif event.button == 4:
                    camera_zoom *= 1.1
                    if camera_zoom > 6.0:
                        camera_zoom = 6.0
                elif event.button == 5:
                    camera_zoom /= 1.1
                    if camera_zoom < 0.3:
                        camera_zoom = 0.3
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 3:
                    panning = False
            elif event.type == pygame.MOUSEMOTION:
                if panning:
                    mouse = Vector(event.pos[0], event.pos[1])
                    delta = mouse - pan_anchor
                    camera_offset = pan_offset_start + delta

        if running:
            sim_time += dt

            for ev in scheduled_events:
                if not ev["done"] and sim_time >= ev["time"]:
                    if ev["kind"] == "fire":
                        fires.append(FireSource(ev["pos"]))
                        evacuation_started = True
                    ev["done"] = True

            update_smoke(smoke_grid, fires, vents, dt)
            phi_dist, phi_smoke = compute_potential_fields(
                exits, smoke_grid, walls, cars, fires
            )
            update_agent_behaviour(
                agents, exits, walls, phi_dist, phi_smoke, smoke_grid, cars, dt
            )
            spawn_cars(cars, lanes, dt, evacuation_started)
            update_cars(
                cars,
                lanes,
                dt,
                fires,
                smoke_grid,
                evacuation_started,
                agents,
                lights_on,
                walls,
            )
            compute_forces_and_integrate(
                agents, walls, exits, smoke_grid, cars, fires, dt
            )

            # Crowd heatmap update
            for ag in agents:
                gx, gy = world_to_grid(ag.pos)
                if 0 <= gx < config.GRID_W and 0 <= gy < config.GRID_H:
                    density_grid[gy][gx] += dt

            filtered_agents = []
            for ag in agents:
                at_exit = False
                for ex in exits:
                    if (ag.pos - ex.position).length() < ex.width * 0.7:
                        at_exit = True
                        break
                if at_exit:
                    agents_escaped += 1
                    last_escape_time = sim_time
                else:
                    filtered_agents.append(ag)
            agents = filtered_agents

        hovered_agent, hovered_car = find_hovered(
            agents, cars, camera_offset, camera_zoom
        )

        screen.fill((0, 0, 0))
        draw_walkway_and_road(screen, camera_offset, camera_zoom)
        draw_grid(screen, camera_offset, camera_zoom)
        draw_smoke(screen, smoke_grid, camera_offset, camera_zoom)
        if evacuation_started:
            draw_heatmap(screen, heatmap_grid, camera_offset, camera_zoom, evacuation_finished)
        draw_lane_markings(screen, camera_offset, camera_zoom)
        draw_walls(screen, walls, camera_offset, camera_zoom)
        draw_exits(screen, exits, camera_offset, camera_zoom)
        draw_fires(screen, fires, camera_offset, camera_zoom)
        draw_vents(screen, vents, camera_offset, camera_zoom)
        draw_cars(screen, cars, camera_offset, camera_zoom)
        draw_agents(screen, agents, camera_offset, camera_zoom)

        if config.FOV_OVERLAY_ENABLED:
            draw_fov(
                screen,
                cars,
                hovered_agent,
                smoke_grid,
                camera_offset,
                camera_zoom,
                lights_on,
                pygame.time.get_ticks(),
            )

        if show_summary:
            draw_density_heatmap(screen, density_grid, camera_offset, camera_zoom)

            font_sum = pygame.font.SysFont("consolas", 18)
            alive_remaining = sum(1 for ag in agents if ag.health > 0.05)
            fatalities = sum(1 for ag in agents if ag.health <= 0.05)

            lines = [
                "EVACUATION SUMMARY",
                f"Agents created: {total_agents_created}",
                f"Evacuated: {agents_escaped}",
                f"Left in tunnel (alive): {alive_remaining}",
                f"Deaths / unconscious: {fatalities}",
            ]
            if agents_escaped > 0:
                lines.append(f"Last agent exit time: {last_escape_time:.1f} s")
            else:
                lines.append("Last agent exit time: --")

            height = 22 * (len(lines) + 1)
            y0 = config.SCREEN_H - height - 10
            x0 = 10
            bg_rect = pygame.Rect(x0 - 8, y0 - 8, 460, height)
            bg_surf = pygame.Surface(bg_rect.size, pygame.SRCALPHA)
            bg_surf.fill((0, 0, 0, 180))
            screen.blit(bg_surf, bg_rect.topleft)

            y = y0
            for line in lines:
                surf = font_sum.render(line, True, (255, 255, 255))
                screen.blit(surf, (x0, y))
                y += 22

        draw_ui(
            screen,
            mode,
            running,
            evacuation_started,
            camera_zoom,
            lights_on,
            num_agents=len(agents),
            num_cars=sum(1 for c in cars if c.state != "gone"),
            hovered_agent=hovered_agent,
            hovered_car=hovered_car,
        )

        if evacuation_finished:
            draw_evac_summary(
                screen,
                escaped_total=escaped_total,
                agents=agents,
                evac_start_time=evac_start_time,
                evac_end_time=evac_end_time,
            )

        pygame.display.flip()


if __name__ == "__main__":
    main()
