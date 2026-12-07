# Autoware Isaac Bridge

An [Autoware](https://autowarefoundation.github.io/autoware-documentation/) ego on
[Isaac Sim](https://developer.nvidia.com/isaac/sim): a PhysX vehicle Autoware drives, the
sensors it sees through, and the vehicle interface between them. The Isaac Sim counterpart of
[autoware_carla_bridge](https://github.com/NEWSLabNTU/autoware_carla_bridge) (acb).

The vehicle is described once, in a vehicle spec
([sim_vehicle_spec](https://github.com/NEWSLabNTU/sim_vehicle_spec), a submodule at
`deps/sim_vehicle_spec`: `vehicles/tesla_model3.yaml`). The Isaac rig the PhysX vehicle and
sensors are built from is generated from it here; Autoware's packages for the same car
(`tesla_model3_description`, `tesla_model3_sensor_kit_launch`, ...) are generated from it in
[autoware_sim_vehicle](https://github.com/NEWSLabNTU/autoware_sim_vehicle) (a submodule at
`deps/autoware_sim_vehicle`), and CARLA's files and the SSv2 catalog in sim_vehicle_spec
itself. Every generated file names the spec's `spec_hash`. The spec describes the real car
and the body each simulator drives; the rig is the body Isaac drives (the spec's
`simulators.isaac`: for the Model 3, `carla-0.9.16`, since the Isaac ego's USD is CARLA
0.9.16's model3), so Autoware runs `vehicle_model:=tesla_model3` on Isaac.

## What is in it

| | |
|---|---|
| `deps/sim_vehicle_spec/` | The vehicle specs (submodule): geometry, mass and centre of mass, wheels, tires, brakes, powertrain, steering, suspension, PhysX settings (`isaac.physx`), sensor mounts and intrinsics, and where each number comes from (its `docs/spec-format.md`) |
| `deps/autoware_sim_vehicle/` | Autoware's packages per car and the Autoware profile (submodule) |
| `deps/sim_vehicle_ecu/` | The car's onboard computers (submodule): the drive unit's controller, the brake module (EBD, ABS, traction control, ESC) and the power steering, on the car's own sensors; `aib.isaac.vehicle` steps them every physics step |
| `src/aib/` | The Python library. Pure (no Isaac, no ROS): the rig generator (`aib.gen`), the PhysX vehicle's parameters, the steering linkage, sensor maths, simulation time (`aib.sim_time`). `aib.ros`: Autoware's vehicle interface and the sensor topics (rclpy). `aib.isaac`: the PhysX vehicle, the RTX lidar, camera, IMU and GNSS, and the `Ego` that ties them to a world. `aib.runner`: one ego in an Isaac world, standalone. `aib.steptest`: open-loop step tests of the vehicle in Isaac |
| `src/aib/config/` | `tesla_model3.rig.yaml`, the Isaac rig (generated from the spec: do not edit), and `ego.yaml`, an ego run of it (the rig, the ROS domain, the node name, hand overrides) |
| `src/aib_launch/` | `isaac_simulator.launch.xml`: Autoware for the Isaac ego. It is autoware_sim_vehicle's profile with nothing added (`vehicle_model:=tesla_model3`, `sensor_model:=tesla_model3_sensor_kit`) |

### How it relates to acb and scensim

- **acb** is the same thing on CARLA: CARLA owns the car, acb_bridge (Rust) publishes its
  sensors and status and applies Autoware's control. aib is the Isaac side's equivalent.
  Both run the same Autoware profile, `autoware_sim_profile` from
  [autoware_sim_vehicle](https://github.com/NEWSLabNTU/autoware_sim_vehicle), on the same
  car's packages: acb's `carla_simulator.launch.xml` is the profile plus `acb_bridge`, aib's
  `isaac_simulator.launch.xml` is the profile with nothing added. Topic names and frames are
  the same, so the same Autoware pipeline consumes them.
- **[scensim](https://github.com/NEWSLabNTU/scensim)**
  runs scenario_simulator_v2 scenarios on CARLA or Isaac Sim. Each simulator is a world
  server behind scensim's world protocol; the Isaac one,
  [scensim_isaac_world](https://github.com/NEWSLabNTU/scensim_isaac_world), is a lockstep world
  (the world, the NPCs) whose ego is this library. It takes the ego's body for its spawn
  reply (box, wheels, `spec_hash`) from the rig.
- Unlike acb, the bridge cannot be a separate ROS node: the sensors render in the process
  that steps the world, and that process runs Isaac Sim's own Python (3.12, its bundled
  rclpy). So the library is imported by the host that owns the world -- scensim_isaac_world, or
  `aib.runner`.

## Quick start

Prerequisites: Ubuntu 22.04, ROS 2 Humble, Autoware 1.5.0 (`/opt/autoware/1.5.0`), Isaac Sim
6.2 installed with pip into a venv (`ISAAC_ROOT`, required: there is no default), and
`git submodule update --init --recursive` for `deps/sim_vehicle_spec`, `deps/sim_vehicle_ecu` and
`deps/autoware_sim_vehicle` (the spec; the car's Autoware packages, the profile, the pilot and
the vehicle check, which `just build` builds).

```bash
just setup      # once: Autoware's messages rebuilt for Isaac's Python
just build      # colcon build --symlink-install against Autoware (checks the generated files first)
just test       # unit tests (no Isaac needed), the generated-file check, the URDF check
just test-isaac # the same pure tests under Isaac's Python 3.12
```

Drive it, standalone (no scenario runner):

```bash
# terminal 1: the Isaac side -- the world, the ego, its sensors and vehicle interface
DISPLAY=:8 just isaac-ego world:=/path/to/Town01_physics.usda pose:=x,y,z,yaw \
    signals:=/path/to/maps/Town01
# terminal 2: Autoware on the ego's domain (1)
ROS_DOMAIN_ID=1 just autoware map_path:=/path/to/maps/Town01
# terminal 3: drive to a goal (or set one in RViz)
ROS_DOMAIN_ID=1 ros2 run autoware_sim_pilot auto_drive --ros-args -p poses_file:=<poses.yaml>
```

Without `world:=` the ego stands on a flat ground plane, which is enough to check the
vehicle and sensors but not to localize against a map. `isaac-ego` also takes `ego:=<yaml>`
(default `src/aib/config/ego.yaml`), `realtime:=true` and `duration:=<s>`.

`signals:=<map dir>` gives the drive traffic lights: nothing commands them without a
scenario, so the runner cycles them as CARLA does, a junction's lights green in turn (10 s
green, 3 s amber: `green_s:=`, `amber_s:=`), and publishes them to Autoware over V2X. It needs
CARLA's light groups in `<map dir>/carla/signal_groups.yaml`, written once per town from
CARLA holding it by scensim's `scripts/generate_signal_groups.py <Town> --map
<map dir> --port <CARLA port>`. Without `signals:=` Autoware stops at every signalised stop
line, its light unknown (docs/design.md, Standalone runner).

`just autoware` passes every `name:=value` to the profile, after its `check_launch_args`
refuses the arguments roadmap 051 renamed (`carla_control:=`, ... are now `sim_control:=`,
...; `vehicle_model:=aib_vehicle` is now `tesla_model3`), naming the new one: ROS launch would
otherwise drop an argument no file declares without a word.

Check the car without Autoware or a scenario:

```bash
just vehicle-check [ego:=<yaml>] [out:=<dir>]
```

It starts the runner headless on a ground plane (`realtime:=true`), waits for the vehicle
interface on the ego config's ROS domain, then runs autoware_sim_vehicle's `vehicle_check`
(`autoware_sim_check`): the contract (topics, types, rates, frames, stamps,
`/robot_description`) and the dynamics run (acceleration and brake steps against
0.35 m/s^2, a steering sweep against the bicycle model). It writes `<out>/report.json`
(default `play_log/vehicle_check/<time>/`), prints PASS or FAIL with what failed, and exits 0
only on PASS.

### The vehicle interface

The ego config's `vehicle_interface` picks the stack the ego faces (`aib.interfaces`, scensim
roadmap 091). Each profile hands the car's control component its own command type, and a
component that takes another is refused.

| `profile` | takes | publishes |
|---|---|---|
| `autoware` (the default) | Autoware's `/control/command/*` | `/vehicle/status/*` |
| `ackermann` | `/drive` (`AckermannDriveStamped`) | `/odom` and tf `odom` to `base_link`, by `vesc_to_odom`'s kinematics on the driven wheels and the tire angle; the rig's IMU on `/sensors/imu/raw` |
| `vesc` | the VESC driver's `commands/motor/*` and `commands/servo/position` | `sensors/core` (the component's telemetry at `core_rate_hz`, default the driver's 50 Hz), `sensors/servo_position_command` (the clipped servo command, at once), and the rig's IMU as the driver gives it: `sensors/imu` (`VescImuStamped`) and `sensors/imu/raw`, both in the VESC's units (g, deg/s, degrees) with no frame_id |

The `vesc` profile is f1tenth's `vesc_driver_node`, so a stack's own `ackermann_to_vesc` and
`vesc_to_odom` run unchanged on it. Its other keys:

- `limits`: the driver's `<name>: [min, max]`, from the stack's `vesc.yaml`. Each command is
  clipped to these, as the driver does. The defaults are f1tenth_system's.
- `namespace`: a prefix for the driver's relative topic names.
- `remap`: `{topic: topic}`, for any profile's topics.

The `ackermann` profile's odometry has keys too: `wheelbase` (default: the rig's), `frames`
(`odom` and `base`) and `publish_tf`. `sensors/core` samples the component's telemetry after every physics step and goes out at `core_rate_hz` of simulation time, each message stamped at its tick, as the driver polls the VESC. Isaac bundles `ackermann_msgs`. `vesc_msgs` comes from
the stack's workspace, built for Isaac's Python:

```bash
AUTOWARE_PREFIX=<workspace>/install/vesc_msgs src/aib/scripts/build_msgs.sh vesc_msgs
```

### A planar lidar

A spec lidar with `message: laser_scan` (sim_vehicle_spec's `docs/spec-format.md`) is a planar
scanner, such as a RoboRacer's Hokuyo UST-10LX. Isaac fires one ring of a full turn at the scan's
step, and the ego publishes the scan's window as `sensor_msgs/LaserScan` on the sensor's topic,
in urg_node's layout (`angle_min` to `angle_max` over `beams`, `range_min`, `range_max`, no
intensities). Beams with no return, or a return out of range, are `+inf`. The QoS is
urg_node's: reliable, depth 20.

Checked in a walled room against the walls' distances from the sensor's true pose: 1080 of 1081
beams within 1.5 mm (median 0.04 mm). The beams that missed hit the room's corners, where its
walls meet.

The scan goes out once per frame, a whole revolution each time. A scanner faster than the
frames (40 Hz under 20 Hz frames) is published at the frame rate. At 40 frames a second a
40 Hz revolution splits across frames, so do not raise the frame rate to match it.

### Sensor faults

A scenario can make a sensor fail for a while (scensim's `scensim.fault`, scensim
`docs/design/sensor-faults.md`), as on acb. The `isaac_vehicle` node serves
`/scensim/vehicle/fault` (`sim_vehicle_interfaces/srv/Fault`) and publishes
`/scensim/vehicle/fault_done` (one JSON object, `{"id", "sensor", "affected"}`) one second
after a fault ends. A `sensor_dropout` asked for while the latest frame is at sim time t holds
back what is stamped in (t, t + duration]: a rig sensor's messages (by its spec name: `top`,
`camera6`, `imu`, `gnss`), the `velocity` or `steering` report, or, on a car that runs the
shipped ECU, one of the ECU's own sensors (`ecu.wheel_speed.<fl|fr|rl|rr>`, `ecu.imu`), which it
then misses at each physics step in the window; sim_vehicle_ecu's degraded mode follows (ESC
and traction control off; ABS off on a missing wheel). The service needs
`sim_vehicle_interfaces` built for Isaac's Python: `just build`, then `just setup`
(`build_msgs.sh sim_vehicle_interfaces`); without it the node logs a warning and serves none.

### Actuator faults

On a car that runs the shipped ECU (sim_vehicle_ecu's `ideal` or `ev`), the same service makes
an actuator fail for a while (scensim #196, scensim `docs/design/actuator-faults.md`). Fault.srv's
`sensor` names the target and its `value` the kind's parameter, NaN for the default. A kind
that takes none (`drive_stuck`, `steer_stuck`, `sensor_dropout`) ignores whatever `value` holds:
an agent that does not send it leaves ROS's 0.0.

| Kind | Target | Value | In the ECU |
|---|---|---|---|
| `drive_loss` | `drive` | remaining in [0, 1), default 0 | the drive unit's delivered torque, drive and regen, scaled |
| `drive_stuck` | `drive` | none | the drive request held (a stuck accelerator); the brakes follow the live request |
| `brake_loss` | `brake`, `brake.front`, `brake.rear`, `brake.<fl\|fr\|rl\|rr>` | remaining in [0, 1), default 0 | that circuit's friction brake torque scaled |
| `steer_stuck` | `steering` | none | the tire angle held |
| `steer_assist_loss` | `steering` | rate in (0, 1), default 0.2 | the steering's rate limit scaled (a slower actuator: there is no torque model) |

A fault asked for while the latest frame is at sim time t covers the ECU's physics steps
in (t, t + duration]: at each the gate hands sim_vehicle_ecu's `ActuatorFaults` to the ECU's step,
whose own holds take the value at the window's first step and let go at the first step after,
and whose degraded mode follows (a brake circuit lost: ESC off; a drive fault: traction control
off). `fault_done` carries the target as `sensor` and the count of ECU steps as `affected`. On a
car that runs its own control component an actuator fault is refused by name, as are an
unknown kind or target, a value out of range, and a second fault on
a target already faulted (a brake circuit sharing a wheel with a faulted one included). The
`steering` target is the actuator; a `sensor_dropout` on `steering` is the report, and the two
may run at once. Fault.srv's `value` is new: Isaac's bindings built before it lack the field,
so rebuild them (`just build`, then `just setup`) after moving `deps/autoware_sim_vehicle`.

### Time

The ego stamps `/clock` and every message with `sim_ns = nanos(sim seconds) + BASE_NS`
(`aib.sim_time`; `BASE_NS` is 1000 s, `nanos` rounds half away from zero), the integer every
part of a run computes from the same simulation time (scensim roadmap 051).
There is no clock setting: the ego config's old `clock_offset` is gone, and a config naming
it is refused at load. Time is monotonic within an episode only. A restarted runner or world
server starts it again, and the profile's `clock_guard` then ends the Autoware stack, which
comes back on the new episode. scensim_isaac_world keeps its time running over its whole
lifetime, so a world load there does not end an Isaac stack (on CARLA it does).

### Changing the vehicle

Change the spec in sim_vehicle_spec (and regenerate there and in autoware_sim_vehicle), move
the `deps/` pins to it, then regenerate the rig:

```bash
just generate          # rewrites src/aib/config/<name>.rig.yaml from deps/sim_vehicle_spec
just check-generated   # what CI (and `just build`, `just test`) runs: fails when stale
```

The rig carries a `Generated from sim_vehicle_spec/vehicles/... (spec_hash ...) do not edit`
header. A hand edit, or a spec pin moved without `just generate`, makes `check-generated`
fail; a unit test checks the rig places the car and every sensor as Autoware's packages do.

## Status

- The pure library and the rig generator are tested here (`just test`).
  `isaac_simulator.launch.xml` is the profile acb's `carla_simulator.launch.xml` runs, without
  acb's bridge.
- The Isaac code (`aib.isaac`, `aib.runner`) is the ego scensim_isaac_world drives in scensim's Isaac
  runs. The camera is untested on Isaac (off in the shipped rig, as on CARLA).
- Powertrain: `ev`, the default (the Model 3 RWD drive unit: motor envelope and lag, regen
  blended with lagged friction brakes, ABS, traction control; road loads through the
  physics), and `ideal` (acb's contract: the requested acceleration is realized). Both
  measured in Isaac (`just isaac-steptest`) and driven by Autoware on Town01 through
  `just isaac-ego` + `just autoware` (docs/design.md, Validation). `physx` and `fmu` are
  reserved.
- The standalone runner has driven: `just isaac-ego` on Town01 with `just autoware`
  (CYCLONEDDS_URI and RMW_IMPLEMENTATION the same on both; `realtime:=true`, or the world
  outruns Autoware), autoware_sim_pilot's `auto_drive` to a goal, arrived.

## Documentation

- [docs/design.md](docs/design.md) -- the pieces, the frame loop, time, the SSoT flow, the onboard computers
- [docs/issues/](docs/issues/) -- defects found, how they were confirmed, their fixes
- sim_vehicle_spec's `docs/spec-format.md` -- the vehicle spec, key by key

## License

Apache License 2.0 ([LICENSE](LICENSE)).
