"""aib's standalone runner: one ego in an Isaac world, no scensim, no SSv2.

    python -m aib.runner --ego config/ego.yaml [--world <usd> | <world.yaml>]
        [--pose x,y,z,yaw | --map-pose x,y,z,yaw]
        [--frame-rate 20] [--physics-dt 0.016667] [--display :8 [--view chase|free]]
        [--realtime] [--duration s]
        [--signals <map dir> [--green-s 10] [--amber-s 3]]

Run it through `just isaac-ego` (Isaac's environment: scripts/isaac_env.sh). It starts Isaac
Sim (headless unless `--display`), loads the world (a USD stage with its own colliders; no
world: a flat ground plane), puts the ego at `--pose` (map frame, base_link on the ground,
yaw in rad) and steps the world in fixed frames forever (or `--duration` s of sim time),
publishing `/clock`, the vehicle status and the sensors on the ego's domain and applying
Autoware's commands -- what scensim's world server does for its ego, without a scenario.
Autoware on the same domain: `just autoware` (aib_launch isaac_simulator.launch.xml).

`--world` takes a USD, or a map's `isaac/world.yaml` (its `usd:` and `map_origin`, the world
being the map less it; scensim_isaac_world reads the same file). With a world.yaml the GNSS is
projected as the map is (`<map>/map_projector_info.yaml`, MGRS or none: aib.frames.Projector)
about `map_origin`, so Autoware's GNSS initialization finds the ego on the map; with a USD or
no world, about (0, 0) as before. `--pose` is in the world frame.

`--realtime` paces frames to the wall clock; without it the world runs as fast as it can,
which Autoware follows through `/clock`.

`--signals <map dir>` gives the ego traffic lights: with no SSv2 to command them, they cycle
as CARLA's do (`aib.signals.Cycle`: a junction's lights green in turn, `--green-s` then
`--amber-s` each, the rest red), from the map dir's signal table and CARLA's groups
(`carla/signal_groups.yaml`), and reach Autoware over V2X every frame, as scensim's world server
sends SSv2's. Without it nothing publishes signals, and Autoware stops at every signalised
stop line, its light unknown.
"""
import argparse
import logging
import math
import os
import signal
import sys
import time

from . import app_exit, frametimes


# The window's chase view, as scensim's recorder's "road" view (scensim_isaac_world.recorder): 7 m
# behind base_link, 3.4 m up, pitched 15 deg down, 80 deg across.
CHASE = {"offset": (-7.0, 0.0, 3.4), "pitch_deg": 15.0, "hfov_deg": 80.0}
# How a host steps the world by default, the one source (steptest steps the same): 20 Hz frames
# of physics steps of 1/60 s, three a frame (scensim issue 196 tried 1/40 s, where the lidar's
# frame-end pose removes its lag, and reverted it: vehicle_check's drive and brake steps failed)
FRAME_RATE = 20.0
PHYSICS_DT = 1 / 60


def frame_substeps(frame_rate=FRAME_RATE, physics_dt=PHYSICS_DT):
    """(substeps a frame, their step in s): whole substeps, at least one, filling the frame."""
    n = max(1, round(1.0 / (frame_rate * physics_dt)))
    return n, 1.0 / (frame_rate * n)


def chase_view(stage, vehicle_path):
    """A camera under the vehicle (so it follows it) made the window's viewport camera: what
    a demo audience watches. The editor's own cameras stay one click away (Perspective)."""
    import math

    from pxr import Gf, UsdGeom

    from .frames import qmul, rpy_quat
    from .sensing import APERTURE_MM, USD_CAMERA_IN_LINK

    path = f"{vehicle_path}/chase_view"
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*CHASE["offset"]))
    q = qmul(rpy_quat(0.0, math.radians(CHASE["pitch_deg"]), 0.0), USD_CAMERA_IN_LINK)
    cam = UsdGeom.Camera.Define(stage, f"{path}/camera")
    cam.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*q))
    cam.CreateHorizontalApertureAttr(APERTURE_MM)
    cam.CreateFocalLengthAttr(APERTURE_MM / (2 * math.tan(math.radians(CHASE["hfov_deg"]) / 2)))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 2000.0))
    try:
        from omni.kit.viewport.utility import get_active_viewport

        get_active_viewport().camera_path = str(cam.GetPath())
    except Exception:  # noqa: BLE001 -- a window without a viewport keeps its own camera
        logging.getLogger("aib").exception("chase view: no active viewport")


def parse_pose(text):
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("pose is x,y,z,yaw")
    x, y, z, yaw = vals
    return (x, y, z), (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


# scensim_isaac_world's default sun and sky (its world.py: SUN, SKY, SUN_ROTATE), for a world that
# brings no light of its own, as the world server adds them
SUN, SKY = "/World/sun", "/World/sky"
SUN_ROTATE = (-50.0, 20.0, 30.0)


def ensure_light(stage):
    """Light a stage that has no light: an RTX camera renders a lightless stage black (the
    NTU twin's world has none; scensim roadmap 059). The lidar needs none.
    Returns whether it added them."""
    from pxr import Gf, UsdGeom, UsdLux

    if any(p.HasAPI(UsdLux.LightAPI) for p in stage.Traverse()):
        return False
    sun = UsdLux.DistantLight.Define(stage, SUN)
    sun.CreateIntensityAttr(2500.0)
    sun.CreateAngleAttr(1.0)
    UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(*SUN_ROTATE))
    UsdLux.DomeLight.Define(stage, SKY).CreateIntensityAttr(600.0)
    return True


def world_files(world):
    """(USD path or "", Projector or None) for `--world`: a USD as it is; a world.yaml's `usd:`
    (relative to the map dir, the one holding isaac/, as scensim_isaac_world resolves it) with the
    map's projector about the file's `map_origin`."""
    if not world:
        return "", None
    if not world.endswith((".yaml", ".yml")):
        return os.path.realpath(world), None
    import yaml

    from .frames import Projector

    with open(world) as f:
        w = yaml.safe_load(f) or {}
    map_dir = os.path.dirname(os.path.dirname(os.path.realpath(world)))
    usd = os.path.realpath(os.path.join(map_dir, w["usd"]))
    origin = tuple(w.get("map_origin") or (0.0, 0.0, 0.0))
    return usd, Projector.from_map(map_dir, origin)


def check_gnss_projector(rig, projector, world):
    """Refuse, at start and by name, an enabled GNSS on a map whose projector has no inverse
    (Local, LocalCartesian, ...: indoor or local maps, the golf cart's basements), rather than
    on its first fix mid-run. Such a map has no pose-free start yet (scensim issue 195)."""
    if projector is None or not projector.unsupported:
        return
    gnss = [s.name for s in rig.of_type("gnss")]
    if gnss:
        raise ValueError(f"{world}: the map's projector_type is {projector.unsupported}, which a "
                         f"GNSS fix has no inverse through; disable the rig's GNSS ({', '.join(gnss)}) "
                         "for this map (indoor or Local maps: no pose-free start yet)")


def world_pose(map_pose, world):
    """A map-frame pose in the world: a world.yaml's map_origin taken off (z by a 5 cm drop, as
    a spawn); with no world.yaml the frames are the same."""
    (x, y, z), q = map_pose
    origin = (0.0, 0.0, 0.0)
    if world and world.endswith((".yaml", ".yml")):
        import yaml

        with open(world) as f:
            origin = tuple((yaml.safe_load(f) or {}).get("map_origin") or origin)
    return (x - origin[0], y - origin[1], z - origin[2] + 0.05), q


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ego", required=True, help="ego config YAML (config/ego.yaml)")
    ap.add_argument("--world", default="",
                    help="USD stage, or a map's isaac/world.yaml, to drive in; empty: a ground plane")
    ap.add_argument("--pose", type=parse_pose, default=parse_pose("0,0,0.05,0"),
                    help="x,y,z,yaw of base_link in the world (m, rad)")
    ap.add_argument("--map-pose", type=parse_pose, default=None,
                    help="x,y,z,yaw of base_link in the map frame instead (a world.yaml's "
                         "map_origin is taken off): a start pose as the map's own coordinates")
    ap.add_argument("--frame-rate", type=float, default=FRAME_RATE, help="frames per second (Hz)")
    ap.add_argument("--physics-dt", type=float, default=PHYSICS_DT,
                    help="physics step (s); default 1/60")
    ap.add_argument("--display", default="", help="X display for a window; empty: headless")
    ap.add_argument("--view", default="chase", choices=("chase", "free"),
                    help="with a window: the viewport follows the ego from behind (chase), or "
                         "stays the editor's own camera (free)")
    ap.add_argument("--realtime", action="store_true", help="pace frames to the wall clock")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this much sim time")
    ap.add_argument("--frame-times", default="",
                    help="CSV of each frame's wall time (without the pacing's sleep); its summary "
                         "is logged at the end. Empty: off")
    ap.add_argument("--signals", default="",
                    help="map dir whose traffic lights to cycle and publish; empty: none")
    ap.add_argument("--green-s", type=float, default=10.0, help="each light's green time (s)")
    ap.add_argument("--amber-s", type=float, default=3.0, help="each light's amber time (s)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("aib")

    from .rig import EgoConfig

    cfg = EgoConfig.load(args.ego)
    cycle = None
    if args.signals:
        from .signals import Cycle

        cycle = Cycle.from_map_dir(args.signals, args.green_s, args.amber_s)
        log.info("signals: %d light group(s), %d regulatory element(s) from %s, %.1f s green "
                 "and %.1f s amber", len(cycle.groups), len(cycle.groups_at(0.0)),
                 args.signals, args.green_s, args.amber_s)
    rig = cfg.load_rig()
    substeps, dt = frame_substeps(args.frame_rate, args.physics_dt)
    if args.display:
        os.environ["DISPLAY"] = args.display
    else:
        os.environ.pop("DISPLAY", None)

    from isaacsim import SimulationApp

    # Kit uploads a crash's minidump to NVIDIA by default: kept on disk only (its dumpDir).
    # Host-specific Kit settings (ISAAC_KIT_ARGS, as scensim_isaac_world's world server takes them):
    # e.g. one GPU on a host whose other GPU is busy,
    # "--/renderer/multiGpu/enabled=false --/renderer/activeGpu=1".
    app = SimulationApp({"headless": not args.display, "extra_args": ["--/crashreporter/url="]
                         + os.environ.get("ISAAC_KIT_ARGS", "").split()})
    code = 0
    try:

        import omni.kit.app
        import omni.physx
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.stage import add_reference_to_stage

        from .isaac.ego import Ego
        from .isaac import ground
        from .isaac.vehicle import ensure_vehicle_scene
        from .ros import EgoRos

        for ext in ("isaacsim.sensors.experimental.rtx", "isaacsim.sensors.rtx.nodes"):
            enable_extension(ext)
        omni.kit.app.get_app().update()
        ros = EgoRos.from_config(cfg, rig)
        ros.publish_clock(0.0)
        world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
        stage = omni.usd.get_context().get_stage()
        usd, projector = world_files(args.world)
        check_gnss_projector(rig, projector, args.world)
        if args.map_pose is not None:
            args.pose = world_pose(args.map_pose, args.world)
        log.info("GNSS projector: %s",
                 projector.name if projector else "TransverseMercator at (0, 0)")
        if usd:
            add_reference_to_stage(usd_path=usd, prim_path="/World/env")
        else:
            ground.add_ground_plane(stage)  # local: no asset root (scensim issue 117)
        if ensure_light(stage):
            log.info("the world brings no light: a default sun and sky added")
        ensure_vehicle_scene(stage)
        world.reset()
        world.play()
        physx = omni.physx.get_physx_interface()
        ego = Ego(rig, ros, stage, "/World/ego", args.pose, name=rig.name, projector=projector,
                  ecu_trace=cfg.ecu_trace)
        # The chassis box is the collider, not a body: the roof lidar sees it (11400 points of
        # the ego itself in Autoware's obstacle cloud, which then stops for "route-obstacle"), so
        # hide it from rendering as scensim does when it puts a catalogue body on the ego.
        from pxr import UsdGeom

        UsdGeom.Imageable(stage.GetPrimAtPath(ego.vehicle.body_path)).MakeInvisible()
        if cfg.body:
            from .isaac.body import dress, load_entry

            dress(stage, "/World/ego", load_entry(cfg.body))

        def warm_step():
            ego.before_substep(dt)
            world.step(render=True)
            ego.after_substep(physx, dt)

        if args.display and args.view == "chase":
            chase_view(stage, "/World/ego")
        frames = ego.warm_up(warm_step)
        log.info("ego %s (%s) at %s; sensors warm after %d frame(s); %d substep(s) of %.4f s "
                 "per frame", rig.name, rig.path, args.pose[0], frames, substeps, dt)

        stop = {"now": False}

        def on_signal(signum, _frame):
            stop["now"] = True

        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        sim_time, frame = 0.0, 0
        times = frametimes.FrameTimes(args.frame_times) if args.frame_times else None
        wall0 = time.monotonic()
        render = ego.renders
        try:
            while not stop["now"] and app.is_running():
                t0 = time.monotonic()
                ego.take_commands()
                for s in range(substeps):
                    ego.before_substep(dt)
                    world.step(render=render and s == substeps - 1)
                    ego.after_substep(physx, dt)
                sim_time += substeps * dt
                frame += 1
                stamp = ros.publish_clock(sim_time)
                ego.publish(sim_time, stamp)
                if cycle is not None:
                    ros.publish_signals(cycle.groups_at(sim_time), stamp)
                if times is not None:
                    times.record(frame, sim_time, time.monotonic() - t0)
                if args.duration and sim_time >= args.duration:
                    break
                if args.realtime:
                    lag = wall0 + sim_time - time.monotonic()
                    if lag > 0:
                        time.sleep(lag)
        except BaseException:
            # its traceback follows (app_exit.code_of); a camera's CameraInfo assertion once
            # stopped the runner after one frame, silently
            log.error("the loop raised at frame %d, sim time %.2f s", frame, sim_time)
            raise
        finally:
            log.info("stopping after %d frame(s), sim time %.2f s", frame, sim_time)
            if times is not None:
                times.close()
                log.info("frame times (%s): %s", args.frame_times, times.summary())
            ego.close()
            ros.close()
    except BaseException as e:  # app.close() would end the process with 0 (scensim issue 118)
        code = app_exit.code_of(e)
    finally:
        app_exit.close(app, code)


if __name__ == "__main__":
    main()
