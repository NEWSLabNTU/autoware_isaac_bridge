"""The ego's sensors on Isaac: RTX lidar, RGB camera, IMU and GNSS. Import after
`SimulationApp` (and after enabling `isaacsim.sensors.experimental.rtx` and
`isaacsim.sensors.rtx.nodes` for the lidar).

Each takes its SensorRig (frame, topic, base_link transform, Isaac options) and publishes
through the ego's EgoRos once per frame, after the frame's physics and render. The IMU and
GNSS are computed from the vehicle's state (`aib.sensing`); the lidar and camera render.
"""
import array
import collections
import logging
import math

import os

from .. import intensity as intensitymod
from .. import lidar_profile as lidarprof
from ..frames import advance, compose, invert, qrot, rpy_quat
from ..sensing import (APERTURE_MM, POINT_FORMATS, USD_CAMERA_IN_LINK, FrameSubsteps, GnssNoise,
                       Periodic,
                       ScanGate, Ticks, gnss_ins_orientation, gnss_noise_settings,
                       gnss_reading, imu_reading,
                       laser_scan_ranges, laser_scan_settings, motion_distort, pack_cloud,
                       point_times, sample_index)

log = logging.getLogger("aib")


def _mount(stage, path, transform):
    from pxr import Gf, UsdGeom

    (t, q) = transform
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*t))
    x.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*q))
    return x


def _matrix(q):
    """The rotation matrix of unit quaternion q (w, x, y, z): columns are the rotated axes."""
    import numpy as np

    return np.array([qrot(q, e) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]).T


def _offset_in(stage, path, root):
    """The prim at `path` in the prim at `root` as (translation, quaternion), rounded to 1e-9
    (identity when they are one prim)."""
    from pxr import UsdGeom

    if path == root:
        return ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    m, _ = UsdGeom.XformCache().ComputeRelativeTransform(stage.GetPrimAtPath(path),
                                                        stage.GetPrimAtPath(root))
    t = tuple(round(float(v), 9) for v in m.ExtractTranslation())
    r = m.ExtractRotationQuat()
    q = tuple(round(float(v), 9) for v in (r.GetReal(), *r.GetImaginary()))
    return (t, q)


# The lidars: beside the vehicles, not under them (`Lidar`)
SENSORS = "/World/aib_sensors"


def _pose_after(vehicle, state, dt):
    """Where `vehicle`'s base_link will be after a substep of `dt`: its body after the last
    substep moved on at its velocities, or its pose as set (a spawn, a teleport) before the
    first."""
    if vehicle.last is not None:
        pos, q, vel = vehicle.last
        return advance((pos, q), vel, state.angular_velocity, dt)
    t, q = vehicle.translate.Get(), vehicle.orient.Get()
    return (tuple(t), (q.GetReal(), *q.GetImaginary()))


class Lidar:
    """An RTX lidar. Its data is `latency` frames old when read (the annotator's: two renders,
    the rig's `isaac.latency_frames`), so a scan takes the stamp of the frame it was rendered in,
    not the one it is read in (scensim docs/issues/015: 0.13 s of lag, 2.6 m at 20 m/s). It goes out
    one frame late with that stamp: sent in the same
    instant as `/clock` of its own frame, a scan races the EKF pose of that stamp to
    ndt_scan_matcher, whose pose buffer then cannot interpolate ("Couldn't interpolate
    pose" -> localization not OK -> MRM for a cycle, scensim roadmap 038). On CARLA the scan
    arrives after the tick's /clock; on a vehicle, 50-100 ms after capture.

    The lidar is not under its vehicle. Isaac never gives back what an RTX lidar's render
    product cost (~105 MB): not destroyed, not paused, not pointed at a lidar at a new path
    (scensim docs/issues/003); and pointing a kept product at a new lidar prim at the old path,
    which does give it back, once hung scensim's world server's renderer. So a lidar prim and its
    render product are made once per vehicle path and sensor, under `SENSORS`, and kept for
    the next vehicle at that path (scensim's world server spawns its egos at the same paths).
    Before each substep the host calls `before_substep`, which puts the lidar where its mount
    will be after that substep.

    As a driver publishes it (rig `isaac:` keys, each defaulting to what a real spinning lidar
    does when the point format carries per-point times, `xyzircaedt`):
    - `publish: scan` sends each revolution once, at the profile's scan rate; `frame` sends
      what the annotator holds every frame (a 10 Hz profile under 20 Hz frames: each scan
      twice). Default `scan`.
    - `point_times`: each point's firing time after the header's stamp (the annotator's
      timestamps), the header at the revolution's first point. Default on for `xyzircaedt`.
    - `motion_distortion`: each point as the sensor saw it from where it was at that time,
      not from the one pose the revolution was rendered from (Autoware's distortion corrector
      undoes it, as on the vehicle). Default `point_times`.
    - `frame_end_pose`: the prim is written at the frame end's pose from the frame's first
      substep on, not at each substep's (sensing.FrameSubsteps; scensim issue 196: the RTX
      lidar casts from the pose before the first substep, (n - 1) substeps early). The
      stamp, the point times and the sensor's track are unchanged. Default `auto`: on only at
      exactly 2 substeps a frame, the one case measured; true or false in the rig wins."""

    renders = True
    kept = {}  # its mount's prim path -> (lidar prim path, render product, annotator, ops)

    def __init__(self, rig, ros, stage, vehicle_path):
        import omni.replicator.core as rep
        from isaacsim.sensors.experimental.rtx import Lidar as RtxLidar

        self.rig, self.ros = rig, ros
        slug = rig.name.replace("/", "_")
        root = f"{SENSORS}/{vehicle_path.strip('/').replace('/', '_')}_{slug}"
        kept = Lidar.kept.get(root)
        # The annotator holds the frame the last vehicle's lidar saw: two renders of its own
        self.fresh = 2
        # The emitter in the message frame: an Isaac lidar emits along its prim's +x with +z up;
        # a sensor whose driver publishes in its own axes (the golf cart's Seyond Falcon: x up,
        # y right, z forward) names the emitter's rotation in that frame, `emitter_rpy`, and
        # its points are turned back into the frame before they go out.
        self.q_emit = rpy_quat(*(float(a) for a in rig.isaac.get("emitter_rpy", (0, 0, 0))))
        self.mount = compose(rig.transform, ((0.0, 0.0, 0.0), self.q_emit))
        if kept is None or not stage.GetPrimAtPath(kept[0]):
            ops = _mount(stage, root, self.mount).GetOrderedXformOps()
            usd = rig.isaac.get("usd")
            # The spec's reflectance table (084): each point's object id and hit normal, which
            # only an OmniLidar authored with auxOutputType FULL at creation reports.
            aux = {"aux_output_level": "FULL"} if rig.isaac.get("intensity") else {}
            if usd:
                # An OmniLidar profile of our own (a lidar Isaac does not ship), by path
                lidar = RtxLidar.create(f"{root}/lidar", usd_path=os.path.expandvars(usd), **aux)
            else:
                lidar = RtxLidar.create(f"{root}/lidar", config=rig.isaac.get("config", "OS1"),
                                        variant=rig.isaac.get("variant", "OS1_REV7_128ch20hz1024res"),
                                        **aux)
                prof = rig.isaac.get("profile")
                if prof:
                    # The spec's firing pattern (084b), CARLA's, over the stock profile's
                    # physics: set before the render product, which reads it once
                    prim = stage.GetPrimAtPath(lidar.paths[0])
                    for name, value in lidarprof.attributes(prof).items():
                        attr = prim.GetAttribute(name)
                        if not attr:
                            raise RuntimeError(f"lidar {rig.name}: the OmniLidar at "
                                               f"{lidar.paths[0]} has no {name}")
                        attr.Set(value)
                    tick = prim.GetAttribute(lidarprof.TICK_RATE)
                    authored = tick.Get() if tick else None
                    new_tick = lidarprof.tick_rate(prof, authored)
                    if new_tick is not None:
                        if not tick:
                            raise RuntimeError(f"lidar {rig.name}: the OmniLidar at "
                                               f"{lidar.paths[0]} has no {lidarprof.TICK_RATE}")
                        tick.Set(new_tick)
                        log.info("lidar %s: ticks at %g Hz, its scan rate (the variant ticked at "
                                 "%s)", rig.name, new_tick, authored)
                    log.info("lidar %s: profile %s, %d rings %g..%g deg, %d columns at %g Hz, "
                             "%g m, no drop-off", rig.name, prof["name"], prof["channels"],
                             prof["lower_fov"], prof["upper_fov"], prof["columns"],
                             prof["rate_hz"], prof["range"])
            rp = rep.create.render_product(lidar.paths[0], resolution=(128, 128))
            annotator = rep.AnnotatorRegistry.get_annotator("IsaacExtractRTXSensorPointCloud")
            annotator.attach([rp.path])
            ids = None
            if aux:
                # the prims there are when the map is made: a body spawned later is placed by
                # its world server's entity boxes (intensity.set_entity_source)
                ids = rep.AnnotatorRegistry.get_annotator("StableIdMap")
                ids.attach([rp.path])
            kept = Lidar.kept[root] = (lidar.paths[0], rp, annotator, ops, ids)
            self.fresh = 0
        path, self.render_product, self.annotator, (self.translate, self.orient), self.ids = kept
        # scensim issue 167: an asset may put its OmniLidar below the prim aib places (Isaac's
        # OS1: its `sensor` 36.22 mm above `lidar`), and the points are measured from the
        # OmniLidar. The root goes where the OmniLidar then lands at the rig's mount, so the
        # points come from where the vehicle's TF says the lidar is.
        self.sensor_mount = self.mount
        self.offset = _offset_in(stage, path, root)
        if self.offset != ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)):
            self.mount = compose(self.sensor_mount, invert(self.offset))
            log.info("lidar %s: its OmniLidar at %s in its root (%s): the root placed so it is at "
                     "the rig's mount", rig.name, tuple(round(v, 5) for v in self.offset[0]), path)
        self.stage = stage
        table = rig.isaac.get("intensity")
        self.table = intensitymod.Table(table) if table else None
        if self.table and self.ids is None:
            log.warning("lidar %s: the intensity table needs a lidar created with auxOutputType "
                        "FULL; the one kept at %s was not: Isaac's own intensity", rig.name, path)
            self.table = None
        self.id_prims = {}      # (low, high) object id -> prim path, from StableIdMap
        self.prim_refl = {}     # prim path -> reflectance (its nearest qcode's)
        self.id_refl = intensitymod.IdReflectance(self._reflectances)
        # The RTX annotator's hitNormal is in the sensor's frame, as its points are (measured
        # 2026-11-18: with the world's, cars came out at a fifth of CARLA's; with the sensor's,
        # within 10 % at 11 m). `normals_frame: world` turns the rays into the world instead.
        self.normals_world = rig.isaac.get("normals_frame", "sensor") == "world"
        self.channels = int(rig.extra.get("channels", 128))
        # `xyzirc` (default) or `xyzircaedt` (Nebula's, as a real Velodyne driver publishes)
        self.point_format = rig.isaac.get("point_format", "xyzirc")
        if self.point_format not in POINT_FORMATS:
            raise ValueError(f"lidar {rig.name}: point_format {self.point_format!r}, "
                             f"not one of {sorted(POINT_FORMATS)}")
        self.rings = bool(rig.isaac.get("rings_by_elevation", False))
        # The spec's firing pattern (084b): rings by the profile's layout, and the first scan
        # checked against it (Kit could serve a cached profile of the same name otherwise)
        self.profile = rig.isaac.get("profile")
        self.profile_checked = False
        # column-phase drift (084e, opt-in; lidar_profile.PhaseJitter says why)
        self.jitter = lidarprof.PhaseJitter.of(self.profile, rig.name)
        self.delta = self.jitter.next() if self.jitter else 0.0
        if self.jitter:
            log.info("lidar %s: column phase drifts within %.3f deg a scan (seed %d)", rig.name,
                     self.jitter.column, self.jitter.seed)
        # a planar lidar published as LaserScan (scensim 091 W19): its layout over the profile
        ls = rig.isaac.get("laser_scan")
        self.scan = laser_scan_settings(ls, self.profile) if ls else None
        self.pub, _ = ros.sensor_publisher(rig)
        self.pending = None
        self.latency = int(rig.isaac.get("latency_frames", 2))
        self.substeps = FrameSubsteps(rig.isaac.get("frame_end_pose", "auto"))
        self.substeps_logged = False
        self.stamps = collections.deque(maxlen=self.latency + 1)  # the last frames' stamps
        self.deltas = collections.deque(maxlen=self.latency + 1)  # their phase turns (084e)
        aedt = self.point_format == "xyzircaedt"
        self.per_scan = rig.isaac.get("publish", "scan") == "scan"
        self.point_times = bool(rig.isaac.get("point_times", aedt)) and aedt
        self.distort = bool(rig.isaac.get("motion_distortion", self.point_times)) and self.point_times
        self.gate = ScanGate()
        # The world's clock (the annotator's timestamps run on it) and the sensor's trajectory
        # on it, a substep apart, for the motion a revolution spans
        self.clock, self.frame_dt, self.frame_start = 0.0, 0.0, 0.0
        self.track = collections.deque(maxlen=256)
        log.info("lidar %s: %s at %s in base_link%s", rig.name, path, rig.translation,
                 " (kept from the last vehicle at this path)" if self.fresh else "")

    def before_substep(self, vehicle, state, dt):
        from pxr import Gf

        after = _pose_after(vehicle, state, dt)
        ahead = self.substeps.ahead()
        written = after if ahead == 1 else _pose_after(vehicle, state, ahead * dt)
        self.substeps.substep()
        (x, y, z), q = compose(written, self.mount)  # the root
        self.clock += dt
        # the track is the sensor's motion only (its OmniLidar's, issue 167): the phase turn is
        # undone whole by unturn
        st, sq = compose(after, self.sensor_mount)
        self.track.append((self.clock, tuple(st), tuple(sq)))
        if self.delta:
            _, q = compose(((x, y, z), q), ((0.0, 0.0, 0.0), rpy_quat(0.0, 0.0, math.radians(self.delta))))
        self.translate.Set(Gf.Vec3d(x, y, z))
        self.orient.Set(Gf.Quatd(*q))

    def ready(self):
        if self.fresh > 0:
            self.fresh -= 1
            return False
        d = self.annotator.get_data()
        if self.scan is not None:  # a planar scanner that sees nothing is ready (issue 003)
            return isinstance(d, dict)
        return isinstance(d, dict) and len(d.get("data", [])) > 0

    def publish(self, state, sim_time, stamp):
        if self.pending is not None:
            self.pub.publish(self.pending)
            self.ros.note_scan(self.pending.header.stamp)  # what the lockstep waits for
        self.stamps.append(stamp)
        self.deltas.append(self.delta)          # the turn this frame was rendered with
        if self.jitter:
            self.delta = self.jitter.next()
        self.frame_dt, self.frame_start = self.clock - self.frame_start, self.clock
        self.substeps.frame()
        if not self.substeps_logged and self.substeps.on is not None:
            self.substeps_logged = True
            log.info("lidar %s: frame_end_pose %s (%s; %s substeps a frame)", self.rig.name,
                     "on" if self.substeps.on else "off",
                     "auto" if self.substeps.frame_end == "auto" else "the rig's",
                     self.substeps.n if self.substeps.n is not None else "not yet counted")
        if self.jitter and len(self.stamps) > 1:   # the first frame_dt includes the warm-up
            # one turn a frame is one turn a revolution only when a revolution is a frame
            rev = 1.0 / float(self.profile["rate_hz"])
            if abs(self.frame_dt - rev) > 1e-4:
                raise RuntimeError(
                    f"lidar {self.rig.name}: phase_jitter needs one revolution a frame; the "
                    f"profile turns in {rev * 1e3:.3f} ms, a frame is {self.frame_dt * 1e3:.3f} ms")
        # the data read now was rendered `latency` frames ago: until then there is no stamp for it
        self.pending = (self._msg(self.stamps[0], sim_time - self.clock)
                        if len(self.stamps) > self.latency else None)

    def _msg(self, stamp, to_sim):
        """The scan the annotator holds, or None (nothing yet, or `publish: scan` and this
        revolution already sent). `to_sim`: the host's sim time less the world's clock."""
        import numpy as np

        d = self.annotator.get_data()
        if not isinstance(d, dict) or not len(d.get("data", [])):
            if self.scan is not None and isinstance(d, dict):
                # nothing in range: a scanner still publishes, every beam +inf (issue 003)
                return self._scan_msg([], stamp)
            return None
        info = d.get("info", {})
        xyz = d["data"]
        n_pts = len(np.asarray(xyz).reshape(-1, 3))
        ring = None
        if self.profile:
            p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
            elev = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
            if not self.profile_checked:
                self.profile_checked = True
                wrong = lidarprof.check(elev, self.profile)
                if wrong:
                    raise RuntimeError(f"lidar {self.rig.name}: profile "
                                       f"{self.profile['name']} not in effect: {wrong}")
                log.info("lidar %s: first scan on profile %s: %d points, %.2f..%.2f deg",
                         self.rig.name, self.profile["name"], n_pts, elev.min(), elev.max())
            ring = lidarprof.rings(elev, self.profile)
        ts = np.asarray(info.get("timestamp", ())).reshape(-1)
        ts = ts if len(ts) == n_pts else None
        if self.per_scan and ts is not None and not self.gate.new(ts):
            return None
        offsets = None
        if self.point_times and ts is not None:
            t0, offsets = point_times(ts)
            if not getattr(self, "_told", False):
                self._told = True
                log.info("lidar %s: %d points a revolution over %.1f ms, first at world %.3f s "
                         "(clock %.3f s)", self.rig.name, n_pts, int(offsets.max()) * 1e-6,
                         t0 * 1e-9, self.clock)
            stamp = self.ros.stamp(t0 * 1e-9 + to_sim)
            if self.distort and len(self.track) > 1:
                # rendered from the pose `latency` frames back; fired over the revolution
                t_ref = self.clock - self.latency * self.frame_dt
                tr = list(self.track)
                xyz = motion_distort(xyz, ts.astype(np.float64) * 1e-9, t_ref,
                                     [a for a, _, _ in tr], [b for _, b, _ in tr],
                                     [c for _, _, c in tr])
        inten = info.get("intensity")
        if self.table is not None:
            spec_inten = self._spec_intensity(xyz, info, n_pts)
            if spec_inten is not None:
                inten = spec_inten / 255.0  # pack_cloud takes [0, 1]
        if self.deltas and self.deltas[0]:
            xyz = lidarprof.unturn(xyz, self.deltas[0])  # the prim was turned by this scan's phase
        if self.q_emit != (1.0, 0.0, 0.0, 0.0):
            xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3) @ _matrix(self.q_emit).T
        if self.scan is not None:
            return self._scan_msg(xyz, stamp)
        n, data = pack_cloud(xyz, inten, info.get("elevation"), self.channels,
                             fmt=self.point_format, rings=self.rings, time_stamp=offsets,
                             ring=ring)
        fields, step = POINT_FORMATS[self.point_format]
        m = self.ros.m
        PF = m["PointField"]
        msg = m["PointCloud2"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.rig.frame
        msg.height = 1
        msg.width = n
        types = {"f4": PF.FLOAT32, "u1": PF.UINT8, "u2": PF.UINT16, "u4": PF.UINT32}
        msg.fields = [PF(name=name, offset=off, datatype=types[t], count=1)
                      for name, off, t in fields]
        msg.is_bigendian = False
        msg.point_step = step
        msg.row_step = step * n
        msg.is_dense = True
        # array.array, not bytes: rclpy copies an array in C, bytes element by element (40 ms)
        msg.data = array.array("B", data)
        return msg

    def _scan_msg(self, xyz, stamp):
        """The revolution as a planar lidar's driver publishes it: sensor_msgs/LaserScan in
        the rig's layout (aib.sensing.laser_scan_ranges), no intensities."""
        s = self.scan
        msg = self.ros.m["LaserScan"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.rig.frame
        msg.angle_min, msg.angle_max = s["angle_min"], s["angle_max"]
        msg.angle_increment = s["angle_increment"]
        msg.time_increment, msg.scan_time = s["time_increment"], s["scan_time"]
        msg.range_min, msg.range_max = s["range_min"], s["range_max"]
        msg.ranges = array.array("f", laser_scan_ranges(xyz, s).astype("float32").tobytes())
        return msg

    def _spec_intensity(self, xyz, info, n_pts):
        """Each point's intensity from the spec's table (084): reflectance of the class of the
        prim it hit x |cos incidence|, uint8; None (Isaac's own) without ids and normals."""
        import numpy as np
        raw_ids, normals = info.get("objectId"), info.get("hitNormal", info.get("normal"))
        if not getattr(self, "_told_keys", False):
            self._told_keys = True
            log.info("lidar %s: annotator info %s", self.rig.name, sorted(info))
        if raw_ids is None or normals is None:
            if not getattr(self, "_told_missing", False):
                self._told_missing = True
                log.warning("lidar %s: no objectId/hitNormal in the annotator's info: Isaac's "
                            "own intensity", self.rig.name)
            return None
        ids = intensitymod.object_ids(raw_ids)
        normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        if len(ids) != n_pts or len(normals) != n_pts:
            log.warning("lidar %s: %d points, %d ids, %d normals: Isaac's own intensity",
                        self.rig.name, n_pts, len(ids), len(normals))
            return None
        pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if self.normals_world:
            # the ray in the world: the sensor's orientation on the points it reports
            pts = pts @ _matrix(self._world_quat()).T
        cos = intensitymod.incidence_cos(pts, normals)
        refl, placed = self.id_refl(ids)
        source = intensitymod.entity_source()
        if not placed.all() and source is not None:
            boxes = source()
            loose = np.flatnonzero(~placed)
            raw = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)[loose]
            world = (raw @ _matrix(self._world_quat()).T
                     + np.asarray(self.translate.Get(), dtype=np.float64))
            hit = intensitymod.box_classes(world, boxes) if boxes else np.full(len(loose), -1)
            for i, (_m, _c, _d, qcode) in enumerate(boxes):
                refl[loose[hit == i]] = self.table.of_qcode(qcode)
            log.debug("lidar %s: %d points without a prim, %d of them in no entity box",
                      self.rig.name, len(loose), int((hit < 0).sum()))
        return intensitymod.intensity(refl, cos)

    def _world_quat(self):
        q = self.orient.Get()
        im = q.GetImaginary()
        return (q.GetReal(), im[0], im[1], im[2])

    def _reflectances(self, keys):
        """(reflectance, keep) of each object id in `keys` (intensity.IdReflectance's resolve):
        the class of its prim (StableIdMap, read when an id is new), or for an id with none
        (a body spawned after the map) the table's default, not kept: its points are placed
        by the entity boxes."""
        if any(k not in self.id_prims for k in keys) and self.ids is not None:
            d = self.ids.get_data()
            raw = d.get("data") if isinstance(d, dict) else d
            n = len(raw) if raw is not None else 0
            if n != getattr(self, "_map_bytes", None) and n >= 4:
                self._map_bytes = n
                self.id_prims.update(intensitymod.stable_id_map(raw))
                log.info("lidar %s: StableIdMap: %d prims", self.rig.name, len(self.id_prims))
        vals, keep = [], []
        for k in keys:
            path = self.id_prims.get(k)
            if path is None:
                vals.append(self.table.default)
                keep.append(False)
                continue
            refl = self.prim_refl.get(path)
            if refl is None:
                refl = self.prim_refl[path] = self.table.of_qcode(self._qcode(path))
            vals.append(refl)
            keep.append(True)
        return vals, keep

    def _qcode(self, path):
        """The nearest Q-code on the prim at `path` or its ancestors (None: unlabelled)."""
        prim = self.stage.GetPrimAtPath(path)
        while prim and prim.IsValid() and not prim.IsPseudoRoot():
            a = prim.GetAttribute(intensitymod.QCODE_ATTR)
            if a and a.HasValue():
                v = a.Get()
                if v:
                    return str(v[0]) if not isinstance(v, str) else v
            prim = prim.GetParent()
        return None

    def close(self):
        """Nothing to tear down: the lidar stays, live, for the next vehicle at this path."""


class Camera:
    """A pinhole RGB camera: Image (rgb8) and CameraInfo at the rig's rate. Not exercised
    by scensim's runs yet (its traffic lights reach Autoware by V2X): off in the shipped rig.

    `auto_exposure: true` (the rig's, or an ego config's override) gives it RTX's auto-exposure,
    as a real camera has: without it a fixed exposure leaves the shade under trees nearly
    black next to a sunlit road (scensim roadmap 059). On Isaac 6.1 that is the camera prim's
    OmniRtxCameraAutoExposureAPI_1, not the global /rtx/post/histogram setting."""

    renders = True

    def __init__(self, rig, ros, stage, vehicle_path):
        import math

        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        self.rig, self.ros = rig, ros
        slug = rig.name.replace("/", "_")
        # The mount is the camera link; the USD camera turned to look down the link's x.
        _mount(stage, f"{vehicle_path}/{slug}_mount", rig.transform)
        cam = UsdGeom.Camera.Define(stage, f"{vehicle_path}/{slug}_mount/camera")
        cam.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*USD_CAMERA_IN_LINK))
        self.width, self.height = int(rig.extra["width"]), int(rig.extra["height"])
        hfov = math.radians(float(rig.extra["horizontal_fov"]))
        cam.CreateHorizontalApertureAttr(APERTURE_MM)
        cam.CreateVerticalApertureAttr(APERTURE_MM * self.height / self.width)
        cam.CreateFocalLengthAttr(APERTURE_MM / (2 * math.tan(hfov / 2)))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
        if rig.extra.get("auto_exposure"):
            from pxr import Sdf

            prim = cam.GetPrim()
            prim.AddAppliedSchema("OmniRtxCameraAutoExposureAPI_1")
            prim.CreateAttribute("omni:rtx:autoExposure:enabled", Sdf.ValueTypeNames.Bool).Set(True)
        self.render_product = rep.create.render_product(str(cam.GetPath()),
                                                        resolution=(self.width, self.height))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([self.render_product.path])
        self.pub, self.info_pub = ros.sensor_publisher(rig)
        self.timer = Periodic(rig.period)
        self.k = list(rig.extra.get("k") or [])

    def ready(self):
        return True

    def publish(self, state, sim_time, stamp):
        if not self.timer.due(sim_time):
            return
        import numpy as np

        d = self.annotator.get_data()
        if d is None or not hasattr(d, "shape") or d.size == 0:
            return
        rgb = np.ascontiguousarray(np.asarray(d)[..., :3], dtype=np.uint8)
        m = self.ros.m
        img = m["Image"]()
        img.header.stamp = stamp
        img.header.frame_id = self.rig.frame
        img.height, img.width = rgb.shape[0], rgb.shape[1]
        img.encoding = "rgb8"
        img.step = 3 * img.width
        img.data = array.array("B", rgb.tobytes())
        self.pub.publish(img)
        info = m["CameraInfo"]()
        info.header = img.header
        info.height, info.width = img.height, img.width
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = self.k
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [self.k[0], 0.0, self.k[2], 0.0, 0.0, self.k[4], self.k[5], 0.0, 0.0, 0.0, 1.0, 0.0]
        self.info_pub.publish(info)

    def before_substep(self, vehicle, state, dt):
        pass  # under the vehicle: PhysX moves it

    def close(self):
        try:
            self.annotator.detach([self.render_product.path])
            self.render_product.destroy()
        except Exception:  # noqa: BLE001
            log.exception("camera %s teardown", self.rig.name)


class Imu:
    """From the vehicle's state: orientation, angular velocity, specific force."""

    renders = False

    def __init__(self, rig, ros, stage=None, vehicle_path=None):
        self.rig, self.ros = rig, ros
        # the vehicle interface decides its topics and units (aib.ros.EgoRos.imu_sender)
        self.send = ros.imu_sender(rig)
        self.timer = Periodic(rig.period)
        # Faster than the frames (a ZED's 100 Hz under 20 Hz frames): every tick of its own
        # clock, each from the last substep's state at or before it, as the hardware samples
        self.ticks = Ticks(rig.period) if rig.period > 0 else None
        self.clock = 0.0
        self.samples = collections.deque(maxlen=512)  # (world time, reading), a substep apart

    def ready(self):
        return True

    def publish(self, state, sim_time, stamp):
        if self.ticks is None:
            if self.timer.due(sim_time):
                self._send(imu_reading(state, self.rig.quat), stamp)
            return
        self.samples.append((self.clock, imu_reading(state, self.rig.quat)))
        to_sim = sim_time - self.clock
        times = [t for t, _ in self.samples]
        for tick in self.ticks.due(sim_time):
            reading = self.samples[sample_index(times, tick - to_sim)][1]
            self._send(reading, self.ros.stamp(tick))

    def _send(self, reading, stamp):
        self.send(reading, stamp)

    def before_substep(self, vehicle, state, dt):
        # `state` is the body after the last substep, at the clock before this one
        if self.ticks is not None:
            self.samples.append((self.clock, imu_reading(state, self.rig.quat)))
        self.clock += dt

    def close(self):
        pass


# L1c (scensim issue 195): GNSS periods the orientation goes out before the first fix
INS_HOLD_PERIODS = 2


class Gnss:
    """From the vehicle's pose: a GBAS fix at the antenna, with the receiver's error
    (`rig.noise`, aib.sensing.GnssNoise), by the map's projector (`projector`, set by Ego; none:
    TransverseMercator at (0, 0)); and with each fix the receiver's orientation, gnss_link's in
    the map with its own error, as GnssInsOrientationStamped (scensim issue 195 L1b: Autoware's
    gnss_poser takes its yaw from it)."""

    renders = False

    def __init__(self, rig, ros, stage=None, vehicle_path=None):
        self.rig, self.ros = rig, ros
        self.projector = None
        self.pub, self.ins_pub = ros.sensor_publisher(rig)
        self.timer = Periodic(rig.period or 0.1)
        self.noise = GnssNoise(gnss_noise_settings(rig.noise))
        self.ins_sent, self.fix_sent = 0, False  # L1c: the orientations published; the first fix
        s = self.noise.settings
        log.info("GNSS %s: %s", rig.name,
                 f"error east/north {s['horizontal_stddev_m']} m, up {s['vertical_stddev_m']} m, "
                 f"bias {s['bias_stddev_m']} m, heading {s['heading_stddev_deg']} deg, attitude "
                 f"{s['attitude_stddev_deg']} deg, seed {self.noise.seed}" if self.noise.enabled
                 else "no error (gnss.enabled false): the antenna's true position")

    def ready(self):
        return True

    def publish(self, state, sim_time, stamp):
        if not self.timer.due(sim_time):
            return
        lat, lon, alt = gnss_reading(state, self.rig.translation, self.projector,
                                     self.noise.offset())
        msg = self.ros.m["NavSatFix"]()
        msg.header.stamp = stamp
        msg.header.frame_id = self.rig.frame
        msg.status.status = 2  # GBAS_FIX, as acb
        msg.status.service = 1
        msg.latitude, msg.longitude, msg.altitude = lat, lon, alt
        msg.position_covariance, msg.position_covariance_type = self.noise.covariance()
        # L1c: the orientation first, and the fix held until the orientation has gone out for
        # INS_HOLD_PERIODS GNSS periods. gnss_poser (autoware_core 1.5.0) starts from a default
        # GnssInsOrientationStamped, an identity quaternion, and publishes every fix with the
        # last orientation it received, so a fix ahead of any orientation became a GNSS pose at
        # yaw 0. Publish order alone is no delivery order across two DDS topics; the hold gives
        # the orientation two periods' margin. Once, for the life of this sensor: a teleport
        # (a scenario's reset) does not hold it again, gnss_poser keeping its last orientation.
        if self.ins_pub is not None:
            o = self.ros.m["GnssInsOrientationStamped"]()
            o.header.stamp = msg.header.stamp
            o.header.frame_id = msg.header.frame_id
            w, x, y, z = gnss_ins_orientation(state.quat, self.rig.quat,
                                              self.noise.orientation_error())
            q = o.orientation.orientation
            q.w, q.x, q.y, q.z = w, x, y, z
            (o.orientation.rmse_rotation_x, o.orientation.rmse_rotation_y,
             o.orientation.rmse_rotation_z) = self.noise.rmse_rotation()
            self.ins_pub.publish(o)
            self.ins_sent += 1
            if self.ins_sent <= INS_HOLD_PERIODS:
                return
        if not self.fix_sent:
            log.info("GNSS %s: the first fix, %d GNSS period(s) after the first orientation",
                     self.rig.name, self.ins_sent - 1 if self.ins_pub is not None else 0)
            self.fix_sent = True
        self.pub.publish(msg)

    def before_substep(self, vehicle, state, dt):
        pass  # read from the vehicle's state

    def close(self):
        pass


KINDS = {"lidar": Lidar, "camera": Camera, "imu": Imu, "gnss": Gnss}


def make(rig, ros, stage, vehicle_path):
    return KINDS[rig.type](rig, ros, stage, vehicle_path)
