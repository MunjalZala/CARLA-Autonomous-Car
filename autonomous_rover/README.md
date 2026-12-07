# Autonomous Rover (CARLA 0.9.15)

A simulated car that follows lanes, drives to destinations, keeps its distance,
stops at red lights, drives around blocked lanes and brakes before collisions.

## Run
1. Start the simulator: double-click `scripts\start_carla.bat` and wait for the city.
2. Start a drive, either by double-clicking one of
   - `scripts\run_choose_route.bat` – **you choose the destination** by clicking on a map of the city
   - `scripts\run_full_demo.bat` – **everything in one drive** (best demo, see below)
   - `scripts\run_full_demo_town05.bat` / `run_full_demo_town03.bat` – the same demo in the other two cities
   - `scripts\run_signs_demo.bat` – routes chosen to pass stop / yield signs and zebra crossings
   - `scripts\run_obstacle_test.bat` – a parked car blocks the lane; the car drives around it
   - `scripts\run_lane_following.bat` – steering from the camera lane detector, 3 minutes
   - `scripts\run_navigation.bat` – three random A→B routes with 15 cars and 8 pedestrians

   or from VS Code: open `main.py` and press Run (▶). That starts navigation in traffic.
   Other runs from the VS Code terminal, for example:
   `python main.py --mode nav --scenario parked --traffic 0 --walkers 0 --routes 1`
   (all options: `python main.py --help`).
3. In the "CARLA autonomous car" window: `M` = choose a new destination on the map, `N` = random new destination, `V` = swap chase view / front camera, `L` = navigation map / LiDAR view, `ESC` = quit.
   Results are printed at the end and saved in `logs/`.

### VS Code setup (once)
Press Ctrl+Shift+P → **Python: Select Interpreter** → **Enter interpreter path** and paste
`C:\Users\Adwait Khaladkar\Downloads\CARLA_0.9.15\WindowsNoEditor\carla-env\Scripts\python.exe`
This is the Python 3.10 environment that has the CARLA client installed.

## Choosing the route
`scripts\run_choose_route.bat` (or `python main.py --pick`) opens a map of the city with the roads,
traffic lights (yellow), stop signs (red S) and yield signs (orange). Click on a road where the car
should go: the A* route appears in blue with its length. `ENTER` starts the drive, another click
changes the destination, `ESC` lets the car pick a random one. When it arrives the map opens again.
While driving, `M` opens the map to change the destination. The simulation is paused while the map
is open. Without the map: `python main.py --goal -50,30` drives to the road nearest x=-50, y=30.

## The window
- **Big view:** chase camera behind our car (a black Mercedes C-Class coupé; CARLA 0.9.15 has no
  S-Class, so the code falls back through `EGO_MODELS` in `scenarios/world_setup.py`).
- **Small view (top right):** the front camera with the detected lane (green = used for steering).
  Press `V` to swap the two.
- **Right panel - navigation map** (sat-nav style): turns with the car, our car as a blue arrow,
  the route in blue, the destination as a red pin, a green banner with the next turn
  ("Turn right - 120 m"), remaining time and distance, and the current speed limit.
- **Right panel - LiDAR view** (press `L`): our car to scale, the LiDAR points (green), the planned
  path (blue) and the signs / markings ahead (red STOP, orange YIELD, white ZEBRA, blue LIMIT).
- **Bottom:** state, speed and limit, obstacle distance, light, lane offset, next sign, controls.

## Full demo: all systems in one drive
`scripts\run_full_demo.bat` (or `python main.py --scenario full --pick --traffic 12 --walkers 10 --routes 0`).
A map of the city opens first: click the destination and press `ENTER`; after arriving the map opens again.

| What happens | Subsystems involved |
|---|---|
| Start on a multi-lane road; a parked car blocks the lane 45 m ahead. The car slows, waits, changes to the free lane, passes, returns | LiDAR obstacles → behaviour (FOLLOW → AVOID) → local planner → control |
| A* route to a random destination through 12 cars and 10 pedestrians, a second route afterwards | global planner, traffic lights, adaptive cruise control |
| Later a pedestrian steps onto the road in front of the car | LiDAR → FOLLOW / emergency brake (safety) → continue |
| The whole time the camera lane detector corrects the steering | lane detection → Pure Pursuit |

The console prints a timeline of every decision (e.g. `[ 12.4 s] FOLLOW -> AVOID: lane blocked, driving around it`),
and the third line in the window shows LiDAR, camera, control and safety status live.
The results summary lists how often each behaviour was used and the scenario events.

## Traffic signs and road markings
| Sign / marking | What the car does | Code |
|---|---|---|
| STOP sign / stop line | Brakes to a full stop at the line, waits 2 s, goes only when the junction is clear (after 15 s only traffic already in the junction blocks it) | `planning/traffic_rules.py` |
| YIELD sign | Slows to 10 km/h; stops at the line only if a car is in the junction or arrives within 4 s | `planning/traffic_rules.py` |
| Speed-limit sign | Drives at most at the posted limit (30 km/h until the first sign), brakes before a lower limit; our own top speed is 40 km/h | `planning/traffic_rules.py` |
| Zebra crossing | Stops before the stripes while a pedestrian is on them or stepping onto them | `planning/traffic_rules.py` |
| Solid lane line | Never changes lane across it (also not to avoid an obstacle) | `planning/local_planner.py` |
| Turn arrows | Routes only use the lane connections the map allows | `planning/global_planner.py` |
| Traffic lights | Stops at red/yellow (unchanged) | `planning/traffic_lights.py` |

Where the signs come from: the HD map (OpenDRIVE landmarks: stop 206, yield 205, speed limit 274),
the sign objects placed in the town (with their trigger area on the road) and the map's crosswalk
outlines. `planning/rule_map.py` combines them. They are read from the simulator, not recognised
from the camera image. `scripts\probe_maps.bat` lists what each town contains: stop signs are in
Town03/04/05/10, yield signs only in Town10 (1) and Town04 (4), speed limits in all towns except Town10.

## Who owns what
| Objective | Files | Output |
|---|---|---|
| Lane detection | `perception/lane_detection.py` | `LaneEstimate` |
| Navigation | `planning/global_planner.py`, `planning/behaviour.py` | route, `Plan` |
| Collision avoidance | `perception/obstacles.py`, `planning/local_planner.py`, `safety/ttc_monitor.py` | `Obstacle`, `SafetyCommand` |
| Control | `control/controllers.py` | `Command` |
| Simulation & integration | `main.py`, `scenarios/world_setup.py`, `evaluation/metrics.py`, `config.py` | logs, results |

All data passed between modules is defined in `interfaces.py`; all tuning values are in `config.py`.

## How it works
- **Lane detection**: lane-marking pixels from the semantic-segmentation camera are projected
  onto the road plane (bird's-eye view), followed outwards with sliding windows and fitted
  with a polynomial. The segmentation camera stands in for a lane-segmentation CNN.
- **Obstacles**: LiDAR points above the road that lie inside the corridor the car is about
  to drive through. Gap and closing speed give the time-to-collision.
- **Navigation**: A* over the map's lane-segment graph; speed is reduced before curves.
- **Behaviour**: lane keep → follow (time gap) → stop at red light → avoid (move to a free
  same-direction lane after 4 s blocked, return when the own lane is free).
- **Control**: PID speed, Pure Pursuit steering. In `nav` mode the camera lane corrects the
  route target; in `lane` mode the camera lane is the target and the map is only a fallback.
- **Safety**: independent emergency brake when TTC < 1.5 s or gap < 2 m.

## Known simplifications
- Traffic-light state and the car's own position come from the simulator, not from sensors.
- Lane changes exist only for avoiding a blocked lane; routes never require one.
- Flat-road assumption in lane detection and LiDAR ground removal.

## Tests without CARLA
`python tests/test_offline.py`
