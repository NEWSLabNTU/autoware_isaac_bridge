"""One ego on Isaac: its PhysX vehicle, its sensors and its ROS 2 side. Import after
`SimulationApp`.

What acb_bridge is to a CARLA vehicle, this is to an Isaac one, in the process that steps
the world (the sensors render there). A host -- scensim's lockstep world server, or aib's own
runner (`aib.runner`) -- owns the stage and the clock and calls, every frame:

    ego.take_commands()                    # Autoware's commands that arrived
    for each physics substep:
        ego.before_substep(dt)             # apply them (the onboard computers, the wheels)
        world.step(...)                    # the host's physics (and the last substep's render)
        ego.after_substep(physx, dt)       # read the body back
    stamp = ros.publish_clock(end)         # the host's /clock, once per frame
    ego.publish(end, stamp)                # vehicle status and sensors

Lockstep, as acb follows CARLA's ticks: the commands that arrived before a frame drive it.
"""
import logging
import time

from ..control import PreMotion, State
from ..sensing import ground_truth
from . import sensors as sensor_kinds
from ..sim_time import sim_ns
from .vehicle import Vehicle, components

log = logging.getLogger("aib")

WARM_UP_FRAMES = 60


class Ego:
    def __init__(self, rig, ros, stage, path, pose, name="ego", box_center=None, box_dims=None,
                 params=None, projector=None, ecu_trace=""):
        """`rig`: an aib.rig.Rig; `ros`: an aib.ros.EgoRos (made once per process); `path`:
        the prim path of the vehicle; `pose`: ((x, y, z), (w, x, y, z)) of base_link.
        `box_center`/`box_dims` override the rig's chassis box (a scenario's declared box),
        `params` its VehicleParams. `projector` (aib.frames.Projector) turns the world into
        the GNSS's lat/lon; none: TransverseMercator at (0, 0), the world being the map.
        `ecu_trace`: a file for the ECU's state, a line per frame (aib.ecu_trace); empty: off."""
        self.rig = rig
        self.name = name
        self.path = path
        self.ros = ros
        self.vehicle = Vehicle(stage, path, params or rig.vehicle, rig.make_component(),
                               box_center or rig.box_center, box_dims or rig.box_dims, pose,
                               ground_clearance=rig.ground_clearance,
                               truth_settings=rig.component.get("truth"),
                               interface=ros.profile)
        self.now = 0.0  # simulation time, s: the last frame's end plus this frame's substeps
        self.trace = None
        if ecu_trace:
            from ..ecu_trace import EcuTrace

            self.trace = EcuTrace.open(ecu_trace)
            log.info("ego %r: the ECU's state goes to %s", name, ecu_trace)
        self.state = State()
        self.pre_motion = PreMotion()  # this session's commands (scensim issue 204)
        self.map_origin = projector.origin if projector is not None else (0.0, 0.0, 0.0)
        self.vehicle.map_origin = self.map_origin
        self.sensors = [sensor_kinds.make(s, ros, stage, path)
                        for s in rig.sensors.values() if s.enabled]
        for s in self.sensors:
            if hasattr(s, "projector"):
                s.projector = projector
            s.before_substep(self.vehicle, self.state, 0.0)
        # faults: the ECU's own sensors (scensim #198) and the actuators (#196) are faultable on
        # the shipped ECU
        ros.faults.ecu = isinstance(self.vehicle.ecu, components.EcuComponent)
        self.vehicle.faults = ros.faults
        ros.reset()

    @property
    def renders(self):
        """Whether a frame must render for this ego's sensors."""
        return any(s.renders for s in self.sensors)

    def warm_up(self, step, frames=WARM_UP_FRAMES):
        """Step (physics and a render) until the rendering sensors deliver: their first
        frames set up the RTX pipeline, seconds on a loaded host, which belong in the spawn
        rather than in the first frame's step. The vehicle stands on its hold brake meanwhile
        (no command yet), which also lets its suspension settle."""
        if not self.renders:
            return 0
        for i in range(frames):
            step()
            if all(s.ready() for s in self.sensors):
                return i + 1
        log.warning("ego %r: sensors not ready after %d warm-up frames", self.name, frames)
        return frames

    # --- the frame -------------------------------------------------------------------------

    def take_commands(self):
        self.ros.now = self.now  # the commands that arrive now arrive at the frame's start
        self.ros.take_commands()
        if self.ros.profile == "autoware":  # which arrival applies (acb's rule, issue 204)
            self.pre_motion.take(self.ros.cmd_arrived, self.ros.cmd, self.state.velocity[0])
        if self.trace is not None:  # scensim issue 223: when, and which Control, by the wall
            self.trace.take(time.time(), self.ros.taken_command())

    def taken_command(self):
        """The command this frame runs (EgoRos.taken_command), or None."""
        return self.ros.taken_command()

    def start_at(self, speed, physx, since_spawn):
        """Start at `speed` m/s at the scenario's start (scensim issue 204); why it cannot, or
        None. From then on the car coasts until a command applies (PreMotion)."""
        if self.ros.profile != "autoware":
            return (f"a {self.ros.profile} ego cannot start at speed yet: only the autoware "
                    "interface's commands follow acb's rule (scensim issue 204)")
        why = self.vehicle.start_at(speed, physx, since_spawn)
        if why is None:
            self.pre_motion.start()
        return why

    def before_substep(self, dt):
        self.vehicle.fault_at = sim_ns(self.now + dt)   # this ECU step, as a fault counts it
        self.vehicle.apply(self.ros.command(self.now), dt, self.state,
                           coast=self.pre_motion.coasting)
        if self.trace is not None:
            self.trace.substep(self.vehicle.ecu)
        self.now += dt
        for s in self.sensors:
            s.before_substep(self.vehicle, self.state, dt)

    def after_substep(self, physx, dt):
        self.vehicle.sample(physx, dt, self.state)
        torques = getattr(self.vehicle, "torques", None)
        self.ros.note_telemetry(self.now, getattr(torques, "telemetry", None))

    def teleport(self, pose, physx):
        self.vehicle.teleport(pose, physx)

    def publish(self, sim_time, stamp):
        """Everything the stack gets for this frame but `/clock` (the host's), at `stamp`."""
        self.now = sim_time
        self.ros.fault_frame(stamp)
        torques = getattr(self.vehicle, "torques", None)
        self.ros.telemetry = getattr(torques, "telemetry", None)
        ws = self.vehicle.wheel_states
        self.ros.publish_status(self.state, stamp,
                                None if ws is None else tuple(w.rotation_speed for w in ws),
                                self.vehicle.driven)
        if self.trace is not None:
            cmd = self.ros.cmd
            self.trace.frame(sim_time, stamp.sec + stamp.nanosec * 1e-9,
                             getattr(cmd, "acceleration", None), getattr(cmd, "velocity", None),
                             float(self.state.velocity[0]),
                             float(self.state.acceleration[0]))
        if self.ros.ground_truth:
            self.ros.publish_ground_truth(ground_truth(self.state, self.map_origin), stamp)
        for s in self.sensors:
            s.publish(self.state, sim_time, stamp)

    def close(self):
        for s in self.sensors:
            s.close()
        if self.trace is not None:
            self.trace.close()
