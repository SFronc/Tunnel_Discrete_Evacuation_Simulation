
import math

WORLD_WIDTH = 678.0
WORLD_HEIGHT = 20.0

GRID_RES = 2.0
GRID_W = int(WORLD_WIDTH / GRID_RES)
GRID_H = int(WORLD_HEIGHT / GRID_RES)

SCREEN_W, SCREEN_H = 1280, 720
BASE_SCALE = 2.0
INITIAL_ZOOM = 1.0

WALKWAY_HEIGHT = 3.0
LANE_WIDTH = 3.0
NUM_LANES_PER_DIR = 2
TOTAL_LANES = NUM_LANES_PER_DIR * 2
ROAD_HEIGHT = LANE_WIDTH * TOTAL_LANES
ROAD_Y_MIN = WALKWAY_HEIGHT
ROAD_Y_MAX = ROAD_Y_MIN + ROAD_HEIGHT

# --- Social force ---
DEFAULT_MASS = 75.0
TAU = 0.5


AGENT_RADIUS_MEAN = 0.25
AGENT_RADIUS_STD = 0.03
DESIRED_SPEED_MEAN = 1.4
DESIRED_SPEED_STD = 0.25

FATAL_COMPRESSION_FORCE = 12000.0
COMPRESSION_THRESHOLD = 3000.0
CRUSH_TIME_AT_FATAL = 30.0

HERDING_WEIGHT = 0.4
WALL_FOLLOW_WEIGHT = 0.2
PASSING_WEIGHT = 0.3
DIR_INERTIA = 0.85
MEMORY_PENALTY = 0.7
WALKWAY_BIAS_WEIGHT = 0.35

# --- Smoke ---
SMOKE_DIFF_COEFF = 0.5
SMOKE_DECAY = 0.01
SMOKE_SOURCE_STRENGTH = 0.8
SMOKE_MAX = 1.2
SMOKE_WIND_VX = 1.5
SMOKE_WIND_VY = 0.0

SMOKE_PATH_BETA = 1.5
CS_FACTOR = 1.5

# --- Traffic ---
CAR_LENGTH = 4.5
CAR_WIDTH = 1.8

CAR_DESIRED_SPEED_MEAN = 20.0
CAR_DESIRED_SPEED_STD = 6.0
CAR_MAX_ACCEL = 1.8
CAR_MAX_DECEL = 7.0  # awaryjne hamowanie ~0.7g
CAR_MIN_GAP = 1.5

CAR_SPAWN_RATE = 0.7
SPAWN_MARGIN = 40.0
RANDOM_BRAKE_RATE = 0.05

LANE_CHANGE_LOOK_AHEAD = 30.0
LANE_CHANGE_SAFE_GAP = 7.0

# --- Visibility / FOV ---
LIGHTS_ON_DEFAULT = True

FOV_MAX_CARS = 60
CAR_FOV_HALF_ANGLE_DEG = 35.0
PED_FOV_HALF_ANGLE_DEG = 60.0
LANE_CHANGE_OBSTACLE_AHEAD = 40.0

OBSTACLE_LANE_CHANGE_ZONE = 60.0  # [m]

# ======== DRIVERS TYPES ========

# Aggressive drivers
# ~15% based on the distribution of cautious/normal/aggressive driving styles
# in driving style studies (May 2021, dynamic driving styles).
KOMBINATOR_SHARE = 0.15

# ======== COURTESY ========

COURTESY_MIN_PROB = 0.1   # luźny ruch -> rzadko kogoś wpuszcza
COURTESY_MAX_PROB = 0.6   # gęsty korek -> często przepuszcza


# ======== OPENED CAR DOORS ========

# Hazard scale
DOOR_STRESS_HAZARD_SCALE = 3.0

# Probability door close in low stress
DOOR_CLOSE_PROB_LOW_STRESS = 0.75

# Probability door change when agent is stressed
DOOR_CLOSE_PROB_HIGH_STRESS = 0.30


# Should CARS react to pedestrians using the field of view model + sight distance?
# False = disabled (more "discreet" model, collisions only).
VISIBILITY_EFFECT_ENABLED = False

FOV_OVERLAY_ENABLED = False

# How far before the obstacle the car should stop (from the bumper to the obstacle) [m]
CAR_STOP_GAP_TO_WALL = 2.5

# how many last cells the pedestrian remembers (to avoid "wandering back and forth")
MEMORY_LEN = 25

# the weight of the "jam-breaking move" (when the agent stands still for too long)
UNSTUCK_WEIGHT = 0.6

FIRE_REPULSION = 40.0

SOCIAL_FORCE_A_REF = 2000.0      # N  (A)
SOCIAL_FORCE_B_REF = 0.08        # m  (B)
SOCIAL_FORCE_K_BODY_REF = 1.2e5  # kg/s^2 (k)
SOCIAL_FORCE_K_TANG_REF = 2.4e5  # kg/(m*s) (kappa)

SOCIAL_FORCE_SCALE = 0.01

A_REP = SOCIAL_FORCE_A_REF * SOCIAL_FORCE_SCALE
B_REP = SOCIAL_FORCE_B_REF
K_BODY = SOCIAL_FORCE_K_BODY_REF * SOCIAL_FORCE_SCALE
K_TANG = SOCIAL_FORCE_K_TANG_REF * SOCIAL_FORCE_SCALE

PRESSURE_THRESHOLD = 50.0
PRESSURE_PUSH_FACTOR = 8e-4


# ======== SMOKE EXTRACTORS ========

VENT_DEFAULT_CAPACITY = 1.5

VENT_DEFAULT_RADIUS = 20.0