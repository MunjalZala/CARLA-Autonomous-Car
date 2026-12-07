"""All tunable parameters in one place."""

# --- connection -----------------------------------------------------------
HOST = "127.0.0.1"      # not "localhost": on Windows that can break the sensor stream
PORT = 2000
TM_PORT = 8000

# --- simulation -----------------------------------------------------------
FPS = 20
DT = 1.0 / FPS

# --- sensors --------------------------------------------------------------
CAM_W, CAM_H, CAM_FOV = 640, 360, 90.0
CAM_X, CAM_Z = 1.5, 1.6              # camera position on the car (m)
CHASE_X, CHASE_Z, CHASE_PITCH = -7.0, 3.0, -15.0   # chase camera behind the car (m, m, deg down)
# driver's view from the driver seat (left-hand drive): x forward, y right, z up from the car's centre (m)
COCKPIT_X, COCKPIT_Y, COCKPIT_Z, COCKPIT_PITCH, COCKPIT_FOV = -0.10, -0.36, 1.20, -6.0, 95
LIDAR_Z = 2.4                         # LiDAR height above the car origin (m)
LIDAR_RANGE = 50.0
LIDAR_CHANNELS = 32
LIDAR_PPS = 200000
ROADLINE_TAG = 24                     # semantic tag of lane markings in CARLA 0.9.15

# --- lane detection -------------------------------------------------------
LANE_X_MIN, LANE_X_MAX, LANE_SLICE = 4.5, 24.5, 4.0
LANE_MIN_PTS = 12
LANE_DEFAULT_WIDTH = 3.5
LANE_MIN_CONF = 0.6                   # confidence needed before control uses vision
LANE_PATH_GATE = 0.7                  # max disagreement vision vs. route (m) in nav mode

# --- obstacle detection ---------------------------------------------------
GROUND_CLEARANCE = 0.4                # LiDAR points lower than this are road surface
OBST_MAX_HEIGHT = 0.2                 # above the LiDAR: ignore (bridges, signs)
CORRIDOR_HALF_WIDTH = 1.3             # half width of the swept path (m)
CAR_FRONT = 2.5                       # car origin -> front bumper (m)
OBST_RANGE = 35.0
MAX_CLOSING_EXTRA = 3.0               # closing speed estimate <= own speed + this (m/s)

# --- planning -------------------------------------------------------------
ROUTE_RES = 1.0                       # spacing of route waypoints (m)
ROUTE_MIN_LEN, ROUTE_MAX_LEN = 150.0, 800.0
CRUISE_SPEED = 40.0 / 3.6             # our own top speed (m/s); signs can only lower it
LAT_ACC_MAX = 2.0                     # limits speed in curves (m/s^2)
STOP_GAP = 6.0                        # standstill distance to an obstacle (m)
TIME_GAP = 1.2                        # following time gap (s)
AVOID_WAIT = 4.0                      # seconds blocked before trying to steer around
AVOID_SPEED = 4.0
OFFSET_RATE = 2.5                     # how fast the lateral offset may change (m/s)

# --- control --------------------------------------------------------------
WHEELBASE = 2.9
PID_KP, PID_KI = 0.5, 0.08
MAX_THROTTLE = 0.75
LOOKAHEAD_MIN, LOOKAHEAD_MAX, LOOKAHEAD_GAIN = 4.5, 12.0, 0.7

# --- traffic rules (signs and road markings) ------------------------------
DEFAULT_LIMIT = 30.0 / 3.6            # urban limit until a speed sign says otherwise (m/s)
RULE_DECEL = 2.0                      # comfortable braking for signs (m/s^2)
STOP_SIGN_WAIT = 2.0                  # full stop at a STOP line for this long (s)
YIELD_SPEED = 10.0 / 3.6              # approach speed at a yield sign (m/s)
YIELD_GAP_TIME = 4.0                  # other car arriving within this time = give way (s)
CROSSWALK_APPROACH = 12.0 / 3.6         # max speed towards an occupied zebra crossing (m/s)
CROSSWALK_LANE_HALF = 2.8             # pedestrian closer than this to our lane centre = in our way (m)
RULE_MAX_WAIT = 15.0                  # after this, only traffic inside the junction blocks us (s)

# --- navigation display -------------------------------------------------------
NAV_AVG_SPEED = 6.0                   # for the time estimate in the map: city average incl. stops (m/s)

# --- safety ---------------------------------------------------------------
TTC_BRAKE = 1.5                       # emergency brake below this time-to-collision (s)
MIN_GAP = 2.0                         # emergency brake below this gap (m)
