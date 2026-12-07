"""The ego's PhysX vehicle and its actuation. Import after `SimulationApp`.

The vehicle's rigid body frame is Autoware's `base_link`: the rear axle centre on the ground,
x forward, z up, so the pose read back is the one the vehicle status reports and Autoware
expects. Geometry and physics are the rig's `VehicleParams` (generated from the vehicle
spec), the suspension tuned per axle to one frequency so the car sits level.

PhysX drives it with no engine model ("drive none"): each wheel's drive torque, brake torque
and steer angle are set directly, every physics step, from the car's onboard computers
(`sim_vehicle_ecu`: the drive unit, the brake module with ABS, traction control and ESC, the
power steering; roadmap 055), which see only what the car's own sensors read: the four wheel
speeds and the body's yaw rate and accelerations. The linkage splits their tire angle into
Ackermann angles (`aib.control`). The road loads (rolling resistance, aerodynamic drag:
`aib.params.road_load`) are a force on the body at its centre of mass (PhysxForceAPI), set
every step from the body's speed. Each step's wheel states (spin, both slips, the tire's
force, contact) are read back for the sensors and the host's surface layer.

Each wheel has its own tire friction table (`/World/vehicleTireFriction/<vehicle>/<wheel>`), with
no ground materials: its default value is the wheel's friction on whatever it stands on, its
axle's `tire_friction` (`Vehicle.tire_frictions`) until a host writes another
(`set_wheel_friction`). Every friction here is the spec's mu; PhysX's table is given mu divided
by `aib.tyre_friction.FILTER_GRIP` (1.154), its tyre's load filter's gain over a car (scensim
issue 108), so the car's grip is the spec's. A host with a surface map (scensim's surface layer, roadmap 047) writes it every substep from the wheel's
ground (`contacts`: where, on what, the load it carries and the tire's rolling direction, the
inputs of scensim's soil layer too); PhysX takes the edit on the next step. The friction-vs-slip graph is
fixed once the simulation runs (PhysX refuses the edit), so a surface's own slip curve is the
host's to apply through the same friction value. The tire's stiffness, sideways and
lengthways, does take while playing (054 step 1): a host scales it per wheel
(`set_wheel_stiffness`) so the force peaks at its ground's own slip (054 T1). The tables live outside the vehicle and stay
when it goes: PhysX refuses to remove a tire friction table while the simulation plays
("removing tire friction tables while playing is not permitted"), so one under the vehicle
failed at every despawn; a vehicle spawned again at the same path takes its tables back.
"""
import collections
import logging
import math
from typing import NamedTuple

from omni.physx.bindings._physx import (VEHICLE_WHEEL_STATE_GROUND_HIT_POSITION,
                                        VEHICLE_WHEEL_STATE_GROUND_SHAPE,
                                        VEHICLE_WHEEL_STATE_IS_ON_GROUND,
                                        VEHICLE_WHEEL_STATE_ROTATION_SPEED,
                                        VEHICLE_WHEEL_STATE_SUSPENSION_FORCE,
                                        VEHICLE_WHEEL_STATE_SUSPENSION_JOUNCE,
                                        VEHICLE_WHEEL_STATE_TIRE_FORCE,
                                        VEHICLE_WHEEL_STATE_TIRE_LATERAL_DIRECTION,
                                        VEHICLE_WHEEL_STATE_TIRE_LATERAL_SLIP,
                                        VEHICLE_WHEEL_STATE_TIRE_LONGITUDINAL_DIRECTION,
                                        VEHICLE_WHEEL_STATE_TIRE_LONGITUDINAL_SLIP)
from omni.physx.scripts.utils import set_custom_metadata
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

from ..bump_stop import BumpStop
from ..control import (LANDED_MPS, SPAWN_DROP_S, SPAWN_SETTLE_S, Command, State, ackermann,
                       body_pitch_deg, coasted, grade_refusal, landed, release_sticky,
                       start_velocity, truth_values, wheel_spin)
from ..deps import use
from ..interfaces import COMMANDS
from ..fault import masked
from ..frames import qconj, qmul, qrot
from .. import physx_readback
from ..params import G, VehicleParams, road_load
from ..tyre_friction import WheelFriction

use("sim_vehicle_ecu")

from sim_vehicle_ecu import Calibration, Request, Sensors  # noqa: E402
from sim_vehicle_ecu.signals import GEAR_DRIVE, GEAR_REVERSE, AckermannCommand  # noqa: E402

log = logging.getLogger("aib")
from sim_vehicle_ecu import component as components  # noqa: E402
from ..ecu_inputs import step_ecu  # noqa: E402 (sim_vehicle_ecu, put on the path above)

GROUPS = "/World/vehicleCollisionGroups"
PLATE_THICKNESS = 0.04  # m, the skid plate (its bottom is what counts)
STIFFNESS_STEP = 0.02  # a stiffness share closer than this to the one written is not written
TIRE_FRICTION = "/World/vehicleTireFriction"
WHEELS = (("frontLeft", True, 1), ("frontRight", True, -1), ("rearLeft", False, 1),
          ("rearRight", False, -1))


class WheelState(NamedTuple):
    """What PhysX reports for one wheel after a step."""

    rotation_speed: float = 0.0  # rad/s, positive rolling forward
    slip: float = 0.0  # longitudinal slip: + the wheel spins faster than the road, - slower
    on_ground: bool = True
    slip_angle: float = 0.0  # rad, PhysX's lateral slip: the contact's velocity off the wheel
    force: tuple = (0.0, 0.0)  # the tire's force on the ground, N: (along, across) the wheel


class Contact(NamedTuple):
    """Where one wheel touched the ground in the last step."""

    on_ground: bool = False
    position: tuple = (0.0, 0.0, 0.0)  # the suspension ray's hit, world frame
    shape: str = ""  # the collider's prim path ("" when off the ground)
    load: float = 0.0  # the suspension force's magnitude, N: what the ground carries
    direction: tuple = (1.0, 0.0, 0.0)  # the tire's rolling direction, world frame, unit


def bind_contact(stage, path, contact, prims):
    """A physics material at `path` from a contact mapping (restitution, static_friction,
    dynamic_friction, combine), bound with the physics purpose on `prims`; its path."""
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    if "restitution" in contact:
        api.CreateRestitutionAttr(float(contact["restitution"]))
    if "static_friction" in contact:
        api.CreateStaticFrictionAttr(float(contact["static_friction"]))
    if "dynamic_friction" in contact:
        api.CreateDynamicFrictionAttr(float(contact["dynamic_friction"]))
    if "combine" in contact:
        px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px.CreateFrictionCombineModeAttr(contact["combine"])
        px.CreateRestitutionCombineModeAttr(contact["combine"])
    for prim in prims:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    return mat.GetPath()


def ensure_vehicle_scene(stage):
    """The physics scene's vehicle context and the collision groups.
    Call before the simulation starts: PhysX ignores the context's axes once it runs."""
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            ctx = PhysxSchema.PhysxVehicleContextAPI.Apply(prim)
            ctx.CreateUpdateModeAttr(PhysxSchema.Tokens.velocityChange)
            ctx.CreateVerticalAxisAttr(PhysxSchema.Tokens.posZ)
            ctx.CreateLongitudinalAxisAttr(PhysxSchema.Tokens.posX)
    if not stage.GetPrimAtPath(GROUPS):
        UsdGeom.Scope.Define(stage, GROUPS)
        chassis = UsdPhysics.CollisionGroup.Define(stage, f"{GROUPS}/chassis")
        query = UsdPhysics.CollisionGroup.Define(stage, f"{GROUPS}/groundQuery")
        # A vehicle's suspension raycasts do not hit its own (or any) chassis.
        chassis.CreateFilteredGroupsRel().AddTarget(query.GetPath())
        query.CreateFilteredGroupsRel().AddTarget(chassis.GetPath())


class Vehicle:
    def __init__(self, stage, path, params: VehicleParams, component, box_center,
                 box_dims, pose, ground_clearance=0.0, truth_settings=None, truth_seed=0,
                 interface="autoware"):
        """`params`: the PhysX vehicle (a rig's `vehicle`); `component`: its control component
        (scensim roadmap 091: a rig's `make_component()`, sim_vehicle_ecu's interface), or a
        `Calibration` for the shipped onboard computers on it; `ground_clearance`: the
        underbody's height (a rig's), where a skid plate goes (0: none); `truth_settings`:
        {input: {latency_s, noise_std}} for the ground truth the component declares, and
        `truth_seed` its noise's seed; `interface`: the vehicle interface's profile
        (aib.interfaces), whose commands the component must take."""
        self.stage = stage
        self.path = path
        self.p = p = params
        if isinstance(component, Calibration):
            component = components.EcuComponent.from_calibration(component)
        components.check(component)
        if component.commands != COMMANDS[interface]:
            raise ValueError(f"control component takes {component.commands!r} commands; the "
                             f"{interface} vehicle interface gives {COMMANDS[interface]!r} ones: "
                             "set the ego config's vehicle_interface.profile to match")
        if not hasattr(component, "debug"):
            component.debug = {}  # what the recorder reads of the shipped ones
        self.ecu = component  # the name the hosts read (`debug`) and reset
        # a host's listener for each step's ECU inputs (aib.ecu_inputs; a recorder, scensim #25)
        self.ecu_inputs = None
        # the ground truth it declared, with each input's latency and noise (scensim 091)
        self.truth = tuple(getattr(component, "truth", ()))
        self.truth_feed = components.TruthFeed(self.truth, truth_settings, truth_seed)
        self.map_origin = (0.0, 0.0, 0.0)  # the host's, for a declared pose
        self.t = 0.0  # since the last reset, s
        self.faults = None    # the host's aib.fault.FaultGate (scensim #198), if any
        self.fault_at = 0     # the sim ns of the step being applied, as the gate counts it
        self.brake_floor = float(getattr(component, "brake_floor", Calibration.brake_floor))
        self.driven = tuple(bool(d) for d in getattr(component, "driven", (True,) * 4))
        ensure_vehicle_scene(stage)
        root = UsdGeom.Xform.Define(stage, path)
        prim = root.GetPrim()
        self.translate = root.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        self.orient = root.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        self._set_xform(pose)
        set_custom_metadata(prim, PhysxSchema.Tokens.referenceFrameIsCenterOfMass, False)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(p.mass)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*p.com))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*p.diagonal_inertia()))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSleepThresholdAttr(0)
        body.CreateStabilizationThresholdAttr(0)
        body.CreateDisableGravityAttr(True)  # the vehicle simulation applies gravity
        # The road loads: a force at the centre of mass, in the body frame, set every step.
        force = PhysxSchema.PhysxForceAPI.Apply(prim)
        force.CreateModeAttr(PhysxSchema.Tokens.force)
        force.CreateWorldFrameEnabledAttr(False)
        force.CreateForceEnabledAttr(True)
        self.road_load = force.CreateForceAttr(Gf.Vec3f(0, 0, 0))

        v = PhysxSchema.PhysxVehicleAPI.Apply(prim)
        v.CreateVehicleEnabledAttr(True)
        if p.wheel_query not in ("raycast", "sweep"):
            raise ValueError(f"wheel_query {p.wheel_query!r}: raycast or sweep")
        # PhysX takes the query type only when it creates the vehicle (issue 077)
        v.CreateSuspensionLineQueryTypeAttr(getattr(PhysxSchema.Tokens, p.wheel_query))
        v.CreateSubStepThresholdLongitudinalSpeedAttr(p.substep_threshold_speed)
        v.CreateLowForwardSpeedSubStepCountAttr(p.physx_substeps)
        v.CreateHighForwardSpeedSubStepCountAttr(p.physx_substeps)
        v.CreateMinPassiveLongitudinalSlipDenominatorAttr(p.min_passive_slip_denominator)
        v.CreateMinActiveLongitudinalSlipDenominatorAttr(p.min_active_slip_denominator)
        v.CreateMinLateralSlipDenominatorAttr(p.min_lateral_slip_denominator)
        v.CreateLongitudinalStickyTireThresholdSpeedAttr(p.sticky_tire_threshold_speed)
        v.CreateLongitudinalStickyTireThresholdTimeAttr(p.sticky_tire_threshold_time)
        v.CreateLongitudinalStickyTireDampingAttr(p.longitudinal_sticky_tire_damping)
        v.CreateLateralStickyTireThresholdSpeedAttr(p.sticky_tire_threshold_speed)
        v.CreateLateralStickyTireThresholdTimeAttr(p.sticky_tire_threshold_time)
        v.CreateLateralStickyTireDampingAttr(p.lateral_sticky_tire_damping)
        # read back from the prim, once: a run's proof of its substeps (scensim issue 196)
        log.info("%s", physx_readback.line(physx_readback.read(v)))

        r, half_t, L = p.wheel_radius, p.wheel_tread / 2, p.wheel_base
        (front_axle, rear_axle), sag = p.suspension()
        # The suspension frame sits so that, sagged under the static load, the wheel centre is
        # at z = r: base_link on the ground at rest. With PhysX's travel longer than the real
        # one the frame rises by the difference: the droop is the real one, and the bump stop
        # stops the wheel at the real travel, short of PhysX's rigid limit.
        px_travel, real_travel = p.travels()
        frame_z = r + (px_travel - sag)
        self.frame_z = frame_z
        self.bump = None  # aib.bump_stop.BumpStop, when PhysX's travel is the longer
        self.bump_enabled = True  # a host with its own (scensim's road layer) turns it off
        if px_travel > real_travel + 1e-9:
            k_max = max(front_axle[1], rear_axle[1])
            sprung = max(front_axle[0], rear_axle[0])
            rate = p.bump_rate or 5.0 * k_max
            # the stop's slope at full compression is 2 rate (aib.bump_stop)
            self.bump = BumpStop(real_travel, p.bump_engagement(), rate,
                                 2.0 * p.bump_damping * math.sqrt(2.0 * rate * sprung))
        self.jounce = None  # per wheel after a step, m from full droop
        self.bump_forces = None  # per wheel, N, the last step's stop forces (for traces)
        self.wheels = []
        self.wheel_paths = [f"{path}/{name}" for name, _, _ in WHEELS]
        self.wheel_states = None  # WheelState per wheel, after a step
        self.contacts = None  # Contact per wheel, after a step
        # each wheel's axle's tyre (scensim roadmap 091 W24: tires.front, tires.rear)
        self.wheel_tires = [p.wheel_tire(is_front) for _, is_front, _ in WHEELS]
        self.tire_frictions = [float(t["tire_friction"]) for t in self.wheel_tires]  # the bases
        # the spec's mu per wheel, written to PhysX as mu / FILTER_GRIP (scensim issue 108)
        self.wheel_friction = WheelFriction(self.tire_frictions)
        self.friction = self.wheel_friction.attrs  # each wheel's table's defaultFrictionValue
        self.friction_values = self.wheel_friction.values  # the spec's mu, as set
        self.tires = []  # each wheel's PhysxVehicleTireAPI
        self.tire_base = []  # each wheel's rig (lateral graph (x, y), longitudinal) stiffness
        self.stiffness_values = [(1.0, 1.0)] * len(WHEELS)  # shares of tire_base, as written
        for i, (name, is_front, side) in enumerate(WHEELS):
            x, y = (L if is_front else 0.0), side * half_t
            sprung, k, c = front_axle if is_front else rear_axle
            rest_load = sprung * G
            wp = f"{path}/{name}"
            w = UsdGeom.Xform.Define(stage, wp)
            w.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(x, y, r))
            wprim = w.GetPrim()
            att = PhysxSchema.PhysxVehicleWheelAttachmentAPI.Apply(wprim)
            wheel = PhysxSchema.PhysxVehicleWheelAPI.Apply(wprim)
            wheel.CreateRadiusAttr(r)
            wheel.CreateWidthAttr(p.wheel_width)
            wheel.CreateMassAttr(p.wheel_mass)
            wheel.CreateMoiAttr(0.5 * p.wheel_mass * r * r)
            wheel.CreateDampingRateAttr(p.wheel_damping_rate)
            # PhysX tire: lateral stiffness rises with load up to lat_stiff_max_load rest
            # loads, where it is lat_stiff_value per N of rest load; longitudinal per g.
            wt = self.wheel_tires[i]
            lat = (float(wt["lat_stiff_max_load"]), float(wt["lat_stiff_value"]) * rest_load)
            tire = PhysxSchema.PhysxVehicleTireAPI.Apply(wprim)
            tire.CreateLateralStiffnessGraphAttr(Gf.Vec2f(*lat))
            tire.CreateLongitudinalStiffnessAttr(float(wt["long_stiff_value"]) * G)
            tire.CreateCamberStiffnessAttr(0.0)
            self.tires.append(tire)
            self.tire_base.append((lat, float(wt["long_stiff_value"]) * G))
            tire.CreateFrictionVsSlipGraphAttr([Gf.Vec2f(*pt) for pt in p.friction_vs_slip])
            table = PhysxSchema.PhysxVehicleTireFrictionTable.Define(
                stage, f"{TIRE_FRICTION}/{path.strip('/').replace('/', '_')}/{name}")
            table.CreateGroundMaterialsRel()
            table.CreateFrictionValuesAttr([])
            self.wheel_friction.attach(
                table.CreateDefaultFrictionValueAttr(self.wheel_friction.default(i)))
            tire.CreateFrictionTableRel().AddTarget(table.GetPath())
            susp = PhysxSchema.PhysxVehicleSuspensionAPI.Apply(wprim)
            susp.CreateSprungMassAttr(sprung)
            susp.CreateSpringStrengthAttr(k)
            susp.CreateSpringDamperRateAttr(c)
            susp.CreateTravelDistanceAttr(px_travel)
            att.CreateIndexAttr(i)
            att.CreateSuspensionTravelDirectionAttr(Gf.Vec3f(0, 0, -1))
            att.CreateSuspensionFramePositionAttr(Gf.Vec3f(x, y, frame_z))
            att.CreateSuspensionFrameOrientationAttr(Gf.Quatf(1, 0, 0, 0))
            att.CreateCollisionGroupRel().AddTarget(f"{GROUPS}/groundQuery")
            comp = PhysxSchema.PhysxVehicleSuspensionComplianceAPI.Apply(wprim)
            comp.CreateWheelToeAngleAttr([])
            comp.CreateWheelCamberAngleAttr([])
            # The suspension pushes at the wheel's centre; the tire at its contact patch, the
            # ground under it, so its force pitches and rolls the body about the CoM's whole
            # height as a real tyre's does (at the centre: a third of the load transfer, scensim
            # issue 023).
            comp.CreateSuspensionForceAppPointAttr([Gf.Vec4f(0.0, 0.0, 0.0, r - frame_z)])
            comp.CreateTireForceAppPointAttr([Gf.Vec4f(0.0, 0.0, 0.0, -frame_z)])
            ctl = PhysxSchema.PhysxVehicleWheelControllerAPI.Apply(wprim)
            self.wheels.append((is_front, ctl.CreateDriveTorqueAttr(0.0),
                                ctl.CreateBrakeTorqueAttr(0.0), ctl.CreateSteerAngleAttr(0.0)))
            # what an operator sees: a wheel (a host with a body hides it)
            cyl = UsdGeom.Cylinder.Define(stage, f"{wp}/render")
            cyl.CreateRadiusAttr(r)
            cyl.CreateHeightAttr(p.wheel_width)
            cyl.CreateAxisAttr(UsdGeom.Tokens.y)
            cyl.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.08, 0.08)])

        # The chassis: the declared box, kept clear of the ground so only the wheels touch it.
        cx, cy, cz = box_center
        dx, dy, dz = box_dims
        bottom = max(cz - dz / 2, r + 0.05)
        top = cz + dz / 2
        cube = UsdGeom.Cube.Define(stage, f"{path}/body")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.10, 0.45, 0.85)])
        UsdGeom.XformCommonAPI(cube.GetPrim()).SetTranslate(Gf.Vec3d(cx, cy, (bottom + top) / 2))
        UsdGeom.XformCommonAPI(cube.GetPrim()).SetScale(Gf.Vec3f(dx, dy, top - bottom))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionGroup.Get(stage, f"{GROUPS}/chassis").GetCollidersCollectionAPI() \
            .CreateIncludesRel().AddTarget(cube.GetPath())
        self.body_path = cube.GetPath()
        # The underbody: the box stays clear of the road, so a rock or a ridge would pass under
        # it. A real car's lowest point is between the axles at its ground clearance, so a
        # plate goes there, clear of the wheels and their steering (each side 5 cm inside the
        # tire), bottom at the clearance over base_link: the body rests within 2 mm of that on
        # its tires (roadmap 066 R4). Hidden: the roof lidar must not see the ego.
        self.plate_path = None
        self.ground_clearance = ground_clearance
        if ground_clearance > 0:
            plate = UsdGeom.Cube.Define(stage, f"{path}/skid_plate")
            plate.CreateSizeAttr(1.0)
            UsdGeom.XformCommonAPI(plate.GetPrim()).SetTranslate(
                Gf.Vec3d(p.wheel_base / 2, 0.0, ground_clearance + PLATE_THICKNESS / 2))
            UsdGeom.XformCommonAPI(plate.GetPrim()).SetScale(Gf.Vec3f(
                p.wheel_base - 2 * r, p.wheel_tread - p.wheel_width - 0.1, PLATE_THICKNESS))
            UsdPhysics.CollisionAPI.Apply(plate.GetPrim())
            UsdPhysics.CollisionGroup.Get(stage, f"{GROUPS}/chassis").GetCollidersCollectionAPI() \
                .CreateIncludesRel().AddTarget(plate.GetPath())
            UsdGeom.Imageable(plate.GetPrim()).MakeInvisible()
            self.plate_path = plate.GetPath()
        # The body's contact material (W24): on the body and the skid plate, both of what the
        # chassis meets walls, objects and rocks with. None: PhysX's default material.
        self.contact_path = None
        if p.contact:
            self.contact_path = bind_contact(stage, f"{path}/contact_material", p.contact,
                                             [cube.GetPrim()] + ([plate.GetPrim()]
                                                                 if self.plate_path else []))
        self.tire_angle = 0.0
        self.torques = None  # the last step's sim_vehicle_ecu.Actuation
        self.last = None  # (position, quat, velocity in world) of the last substep
        self.poses = collections.deque(maxlen=FALLBACK_STEPS_MAX)  # the fallback's window
        self.vels = collections.deque(maxlen=FALLBACK_STEPS_MAX)
        self.rb_view = self.rb_sim = None  # PhysX's tensor view of the body (issue 086)
        self.velocity_source = "physx"  # or "positions" when no view serves
        self.attach = [((L if is_front else 0.0), side * half_t, frame_z)
                       for _, is_front, side in WHEELS]
        self._force_at = None  # (simulation interface, stage id, body id), at the first force

    # --- Pose ------------------------------------------------------------------------------

    def _set_xform(self, pose):
        (x, y, z), (w, qx, qy, qz) = pose
        self.translate.Set(Gf.Vec3d(x, y, z))
        n = math.sqrt(w * w + qx * qx + qy * qy + qz * qz) or 1.0
        self.orient.Set(Gf.Quatd(w / n, qx / n, qy / n, qz / n))

    def teleport(self, pose, physx):
        """Put it at `pose` at rest (a scenario's teleport)."""
        self._set_xform(pose)
        body = self.stage.GetPrimAtPath(self.path)
        UsdPhysics.RigidBodyAPI(body).GetVelocityAttr().Set(Gf.Vec3f(0, 0, 0))
        UsdPhysics.RigidBodyAPI(body).GetAngularVelocityAttr().Set(Gf.Vec3f(0, 0, 0))
        try:
            physx.set_vehicle_to_rest_state(self.path)
        except Exception:  # noqa: BLE001 - not simulated yet: the USD pose is all there is
            pass
        self.last = None
        self.wheel_states = None
        self.contacts = None
        self.road_load.Set(Gf.Vec3f(0, 0, 0))
        self.jounce = None
        if self.bump is not None:
            self.bump.reset()
        self.ecu.reset()
        self.truth_feed.reset()
        self.t = 0.0
        self.tire_angle = 0.0

    # --- Actuation -------------------------------------------------------------------------

    def start_at(self, speed, physx, since_spawn):
        """Start the car at `speed` m/s along its body x (scensim issue 204): the body's
        velocity and its wheels' spin to match, the onboard computers reset so they read the
        speed from the wheels. Returns why it cannot (not landed from its spawn, too steep, not
        stepped yet), or None. The caller makes it coast until a command applies."""
        if self.last is None:
            return "the car has not been stepped since its spawn (scensim issue 204)"
        pos, q, vel_w = self.last
        vz = vel_w[2]
        if not landed(since_spawn, vz):
            return (f"the car has not landed from its spawn: {since_spawn:.2f} s after it, at "
                    f"{vz:+.3f} m/s vertically (still under {LANDED_MPS} m/s after "
                    f"{SPAWN_DROP_S} s, or {SPAWN_SETTLE_S} s; scensim issue 204)")
        why = grade_refusal(body_pitch_deg(q))
        if why:
            return why
        v = start_velocity(q, speed)
        view = self._view()
        if view is not None:
            import numpy as np

            vel = view.get_velocities()
            vel[0, :3] = v
            vel[0, 3:6] = 0.0
            view.set_velocities(vel, np.array([0], dtype=np.uint32))
        else:
            UsdPhysics.RigidBodyAPI(self.stage.GetPrimAtPath(self.path)).GetVelocityAttr().Set(
                Gf.Vec3f(*v))
        spin = wheel_spin(speed, self.p.wheel_radius)
        for wp in self.wheel_paths:
            physx.set_wheel_rotation_speed(wp, spin)
        self.ecu.reset()
        self.last = (pos, q, v)
        log.info("vehicle %s starts at %.3f m/s, pitch %.2f deg, its wheels at %.2f rad/s, "
                 "%.2f s after its spawn at %+.3f m/s vertically (scensim issue 204)",
                 self.path, speed, body_pitch_deg(q), spin, since_spawn, vz)
        return None

    def apply(self, cmd: Command, dt, state: State, coast=False):
        """One physics step's actuation: the vehicle interface's `cmd` as the by-wire request,
        the car's sensors as the last step left them, through the onboard computers."""
        if isinstance(cmd, Command):  # Autoware's: the by-wire request
            request = Request(cmd.acceleration, cmd.velocity, cmd.tire_angle, cmd.gear)
            velocity, gear = cmd.velocity, cmd.gear
        elif isinstance(cmd, AckermannCommand):  # the component reads it as it is
            request = cmd
            velocity = cmd.speed if cmd.age < math.inf else 0.0
            gear = GEAR_REVERSE if velocity < 0 else GEAR_DRIVE
        else:  # VescCommand: what moves the car is the component's alone (no release)
            request, velocity, gear = cmd, 0.0, GEAR_DRIVE
        sensors = self.sensors(state)
        # an actuator fault in force at this step (scensim #196): into the ECU's own step
        faults = None if self.faults is None else self.faults.actuator_faults(self.fault_at)
        act = components.checked(step_ecu(self.ecu, request, sensors, dt, self.ecu_inputs,
                                          faults=faults))
        if coast:  # started at speed, no command applies yet (scensim issue 204)
            act = coasted(act)
        self.actuate(act, dt, state, velocity, gear)

    def actuate(self, act, dt, state: State, velocity=0.0, gear=GEAR_DRIVE):
        """One physics step's actuation from `act` (an Actuation: four drive and brake torques
        and the tire angle) computed outside this vehicle: what `apply` does after its onboard
        computers, for a host that steps the control component itself, batched over many cars
        (scensim roadmap 092 K2). `velocity` and `gear` are the request's, for the
        sticky-tire release (`release_sticky`); a VESC's are 0 and drive."""
        p = self.p
        self.torques = act
        self.t += dt
        self.tire_angle = act.tire_angle
        if p.ackermann:
            left, right = ackermann(self.tire_angle, p.wheel_base, p.wheel_tread)
        else:
            left = right = self.tire_angle
        angles = (left, right, 0.0, 0.0)  # WHEELS' order
        drives, brakes = release_sticky(act.drive, act.brake, velocity, gear,
                                        self.brake_floor, p.release_torque, self.driven,
                                        speed=state.velocity[0],
                                        standing=p.sticky_tire_threshold_speed)
        for (_, d, b, s), drive, brake, angle in zip(self.wheels, drives, brakes, angles):
            d.Set(drive)
            b.Set(brake)
            s.Set(angle)
        self.road_load.Set(Gf.Vec3f(road_load(p, state.velocity[0]), 0.0, 0.0))
        self._apply_bump_stop(dt)

    def _apply_bump_stop(self, dt):
        """The bump stop's force at each wheel's attachment, along the body's z, for the coming
        step (PhysX clears a force applied at a position after each step)."""
        if self.bump is None or not self.bump_enabled or self.jounce is None or self.last is None:
            return
        forces = self.bump.step(self.jounce, dt)
        self.bump_forces = forces
        if not any(forces):
            return
        if self._force_at is None:
            import omni.physx
            import omni.usd
            from pxr import PhysicsSchemaTools
            self._force_at = (omni.physx.get_physx_simulation_interface(),
                              omni.usd.get_context().get_stage_id(),
                              PhysicsSchemaTools.sdfPathToInt(self.path))
        sim, stage_id, body = self._force_at
        pos, q, _ = self.last
        up = qrot(q, (0.0, 0.0, 1.0))
        for f, a in zip(forces, self.attach):
            if f > 0.0:
                at = tuple(c + d for c, d in zip(pos, qrot(q, a)))
                sim.apply_force_at_pos(stage_id, body, tuple(f * u for u in up), at)

    def sensors(self, state: State):
        """What the car's own sensors read after the last step: the wheel speed sensors and
        the brake module's yaw-rate and acceleration sensor (body frame). None before PhysX
        has stepped the wheels."""
        if self.wheel_states is None:
            return None
        truth = None
        if self.truth:
            truth = self.truth_feed(self.t, truth_values(state, self.wheel_states, self.truth,
                                                         self.map_origin))
        s = Sensors(tuple(w.rotation_speed for w in self.wheel_states),
                    state.angular_velocity[2], state.acceleration[0], state.acceleration[1],
                    truth)
        if self.faults is not None:   # a fault on one of the ECU's sensors (scensim #198)
            s = masked(s, *self.faults.ecu_mask(self.fault_at))
        return s

    def set_wheel_stiffness(self, i, lateral, longitudinal):
        """Wheel `i`'s tire stiffness from the next step on, as shares of the rig's: the lateral
        stiffness graph's value and the longitudinal stiffness. Written only when either moves
        by more than STIFFNESS_STEP of itself, so a host may call it every substep."""
        last = self.stiffness_values[i]
        if all(abs(new / old - 1.0) <= STIFFNESS_STEP for new, old in
               zip((lateral, longitudinal), last)):
            return
        tire = self.tires[i]
        (x, y), long_base = self.tire_base[i]
        tire.GetLateralStiffnessGraphAttr().Set(Gf.Vec2f(x, y * float(lateral)))
        tire.GetLongitudinalStiffnessAttr().Set(long_base * float(longitudinal))
        self.stiffness_values[i] = (lateral, longitudinal)

    def set_wheel_friction(self, i, mu):
        """Wheel `i`'s (WHEELS order) friction from the next step on; written only when it
        changes, so a host may call it every substep. `mu` is the spec's; PhysX is given
        mu / FILTER_GRIP (aib.tyre_friction, scensim issue 108)."""
        self.wheel_friction.set(i, mu)

    # --- State -----------------------------------------------------------------------------

    def _wheel_states(self, physx):
        """Each wheel's spin and longitudinal slip, and where it touches the ground, after the
        step (None, None if PhysX has none)."""
        out, contacts, jounce = [], [], []
        for wp in self.wheel_paths:
            try:
                w = physx.get_wheel_state(wp)
            except Exception:  # noqa: BLE001 - not simulated yet
                return None, None
            if not w:
                return None, None
            on_ground = bool(w[VEHICLE_WHEEL_STATE_IS_ON_GROUND])
            jounce.append(float(w[VEHICLE_WHEEL_STATE_SUSPENSION_JOUNCE]))
            f = w[VEHICLE_WHEEL_STATE_TIRE_FORCE]
            out.append(WheelState(
                float(w[VEHICLE_WHEEL_STATE_ROTATION_SPEED]),
                float(w[VEHICLE_WHEEL_STATE_TIRE_LONGITUDINAL_SLIP]),
                on_ground, float(w[VEHICLE_WHEEL_STATE_TIRE_LATERAL_SLIP]),
                (_dot(f, w[VEHICLE_WHEEL_STATE_TIRE_LONGITUDINAL_DIRECTION]),
                 _dot(f, w[VEHICLE_WHEEL_STATE_TIRE_LATERAL_DIRECTION]))))
            if on_ground:
                f = w[VEHICLE_WHEEL_STATE_SUSPENSION_FORCE]
                contacts.append(Contact(
                    True, tuple(float(c) for c in w[VEHICLE_WHEEL_STATE_GROUND_HIT_POSITION]),
                    str(w[VEHICLE_WHEEL_STATE_GROUND_SHAPE]),
                    math.sqrt(sum(float(c) ** 2 for c in f)),
                    tuple(float(c) for c in w[VEHICLE_WHEEL_STATE_TIRE_LONGITUDINAL_DIRECTION])))
            else:
                contacts.append(Contact())
        self.jounce = jounce
        return out, contacts

    def sample(self, physx, dt, state: State):
        """Read the body after one physics step (base_link frame).

        The velocities are PhysX's own, read through a tensor view of the body (`_physx_velocity`),
        moved from the centre of mass to base_link; the acceleration is their difference over the
        step. Differencing the float32 pose instead (twice, for the acceleration) was noise at a high
        physics rate or far from the world's origin (scensim issue 086: 0.2 m/s^2 at 60 Hz 1 km out,
        on a gentle ramp). Without a view (a host whose tensor API cannot serve), the pose is
        differenced over a fixed 1/60 s window (FALLBACK_WINDOW_S), the velocity and then the
        acceleration, so a higher rate is no worse than 60 Hz and 60 Hz is as before."""
        t = physx.get_rigidbody_transformation(self.path)
        pos = tuple(float(c) for c in t["position"])
        rx, ry, rz, rw = (float(c) for c in t["rotation"])
        q = (rw, rx, ry, rz)
        measured = self._physx_velocity(q) if dt > 0 else None
        if self.last is None or dt <= 0:
            vel_w, omega_w = measured or ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            acc = (0.0, 0.0, 0.0)
            self.poses = collections.deque([(pos, q)], maxlen=FALLBACK_STEPS_MAX)
            self.vels = collections.deque([vel_w], maxlen=FALLBACK_STEPS_MAX)
        else:
            _, _, lv = self.last
            self.poses.append((pos, q))
            if measured is not None:
                vel_w, omega_w = measured
                self.velocity_source = "physx"
                acc = qrot(qconj(q), tuple((a - b) / dt for a, b in zip(vel_w, lv)))
            else:
                vel_w, omega_w = self._differenced(dt)
                self.velocity_source = "positions"
                # the windowed velocity, differenced over the same window
                k = max(1, min(len(self.vels), int(round(FALLBACK_WINDOW_S / dt))))
                acc = qrot(qconj(q), tuple((a - b) / (k * dt) for a, b in zip(vel_w, self.vels[-k])))
            self.vels.append(vel_w)
        omega = qrot(qconj(q), omega_w)
        self.last = (pos, q, vel_w)
        self.wheel_states, self.contacts = self._wheel_states(physx)
        state.position = pos
        state.quat = q
        state.velocity = qrot(qconj(q), vel_w)
        state.angular_velocity = omega
        state.acceleration = acc
        state.tire_angle = self.tire_angle


    def _physx_velocity(self, q):
        """PhysX's (linear, angular) velocity of base_link in the world frame, from a tensor view of
        the body (its centre of mass's velocity moved to base_link: v - w x r, r the centre of mass
        from base_link in the world frame), or None when no view can serve."""
        view = self._view()
        if view is None:
            return None
        try:
            v = view.get_velocities()
        except Exception:  # noqa: BLE001 - a view the stage has since invalidated
            self.rb_view = None
            return None
        lin = tuple(float(c) for c in v[0, :3])
        ang = tuple(float(c) for c in v[0, 3:6])
        r = qrot(q, tuple(float(c) for c in self.p.com))
        wxr = (ang[1] * r[2] - ang[2] * r[1], ang[2] * r[0] - ang[0] * r[2], ang[0] * r[1] - ang[1] * r[0])
        return tuple(a - b for a, b in zip(lin, wxr)), ang

    def _view(self):
        """The body's rigid-body view, made on first use and again after the stage invalidated it;
        None (and the fallback) when the tensor API cannot give one."""
        view = getattr(self, "rb_view", None)
        sim = _sim_view()
        if sim is None:
            return None
        if view is not None and sim is getattr(self, "rb_sim", None):
            return view
        try:
            view = sim.create_rigid_body_view([self.path])
        except Exception as e:  # noqa: BLE001
            log.warning("vehicle %s: no tensor view of the body (%s): velocities from the pose",
                        self.path, e)
            view = None
        if view is not None and (getattr(view, "_backend", True) is None or view.count != 1):
            view = None
        self.rb_view, self.rb_sim = view, sim
        return view

    def _differenced(self, dt):
        """The fallback: velocity and angular velocity of the pose over the last FALLBACK_WINDOW_S
        (at least one step), world frame."""
        k = max(1, min(len(self.poses) - 1, int(round(FALLBACK_WINDOW_S / dt))))
        (p0, q0), (p1, q1) = self.poses[-1 - k], self.poses[-1]
        span = k * dt
        vel = tuple((a - b) / span for a, b in zip(p1, p0))
        dq = qmul(qconj(q0), q1)  # body-frame rotation over the window
        if dq[0] < 0:
            dq = tuple(-c for c in dq)
        s = math.sqrt(dq[1] ** 2 + dq[2] ** 2 + dq[3] ** 2)
        angle = 2 * math.atan2(s, dq[0])
        omega_b = (0.0, 0.0, 0.0) if s < 1e-12 else tuple(c / s * angle / span for c in dq[1:])
        return vel, qrot(q1, omega_b)


FALLBACK_WINDOW_S = 1.0 / 60.0  # the pose difference's window without a tensor view (issue 086)
FALLBACK_STEPS_MAX = 64
_SIM = [None, False]  # the process's tensor simulation view, and whether it failed


def _sim_view():
    """One omni.physics.tensors simulation view for the process (numpy), made after the stage
    plays and again when the stage invalidated it; None when the tensor API cannot serve."""
    sim = _SIM[0]
    if sim is not None and sim.is_valid:
        return sim
    try:
        import omni.physics.tensors as tensors
        import omni.usd

        sim = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id())
        sim.set_subspace_roots("/")
    except Exception as e:  # noqa: BLE001
        if not _SIM[1]:
            log.warning("no tensor simulation view (%s): vehicle velocities from the pose", e)
            _SIM[1] = True
        sim = None
    _SIM[0] = sim
    return sim


def _dot(a, b):
    return sum(float(x) * float(y) for x, y in zip(a, b))
