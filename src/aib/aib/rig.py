"""The Isaac rig: the generated file the library builds an ego from, and the ego config that
names it. Pure.

A rig (`config/<vehicle>.rig.yaml`, written by `aib.gen` from a vehicle spec) is the vehicle:
its flat physics (`VehicleParams`), its chassis box, its sensors in base_link. Loading it also
loads the spec it names (relative to the rig, else under `deps/`; or absolute) for the car's onboard computers' calibration
(`sim_vehicle_ecu.Calibration`), and refuses a spec whose `spec_hash` is not the rig's. An ego
config (`config/ego.yaml`) is a run of it: which rig, the ROS domain, and hand overrides of
the PhysX vehicle, the calibration and the sensors, applied last.

A vehicle may live outside scensim: an ego config, its rig, the rig's spec, its body and its
sensors' USD profiles name each other by paths relative to the file that names them, so a
user's repository keeps them side by side (docs/vehicle-from-another-repository.md).
"""
from dataclasses import dataclass, field, fields
from pathlib import Path

from .deps import DEPS, use
from .params import VehicleParams

use("sim_vehicle_spec", "sim_vehicle_ecu")

from sim_vehicle_ecu import Calibration  # noqa: E402
from sim_vehicle_ecu import component as components  # noqa: E402

SENSOR_OVERRIDES = ("enabled", "topic", "frame", "rate_hz", "isaac", "auto_exposure")


@dataclass
class SensorRig:
    name: str
    type: str
    enabled: bool
    link: str
    frame: str
    topic: str
    translation: tuple
    quat: tuple  # w, x, y, z
    extra: dict = field(default_factory=dict)  # channels, width, k, info_topic, ...
    isaac: dict = field(default_factory=dict)
    # a GNSS's receiver error (aib.sensing.gnss_noise_settings); {}: GNSS_NOISE_DEFAULTS. The
    # ego config's `gnss` sets it (EgoConfig.load_rig)
    noise: dict = field(default_factory=dict)

    @property
    def transform(self):
        return (tuple(self.translation), tuple(self.quat))

    @property
    def period(self):
        rate = float(self.extra.get("rate_hz") or 0.0)
        return 1.0 / rate if rate > 0 else 0.0


@dataclass
class Rig:
    name: str
    vehicle: VehicleParams
    ecu: Calibration  # the onboard computers', from the spec
    box_center: tuple
    box_dims: tuple
    catalogue_model: str = ""
    ground_clearance: float = 0.0  # m, the skid plate's height; 0: no plate
    sensors: dict = field(default_factory=dict)  # name -> SensorRig
    assumptions: list = field(default_factory=list)
    spec_hash: str = ""  # the sim_vehicle_spec spec this rig was generated from
    # what drives the car on Isaac (sim_vehicle_spec's isaac_physics_hash of the body it runs):
    # a reference measured on this rig names it, so a comparison across two says so
    isaac_physics_hash: str = ""
    path: str = ""
    spec_file: str = ""  # that spec's file (spec_path): a component's relative files are its
    spec: dict = field(default_factory=dict)  # that spec's document (the component's car)
    # a run's control component in place of the spec's (scensim roadmap 091):
    # {entry_point, params, truth: {<declared input>: {latency_s, noise_std}}, paths: [<dir>]}
    # (paths: where its package's site-packages are, appended to sys.path); empty: the spec's
    component: dict = field(default_factory=dict)

    def make_component(self, seed=0):
        """The car's control component (sim_vehicle_ecu.component): a run's, else the spec's
        `component` powertrain, else the shipped onboard computers on this rig's calibration
        (its ego config's `ecu` overrides applied)."""
        model = (self.spec.get("powertrain") or {}).get("model")
        import sys
        for path in self.component.get("paths") or ():  # where its package is (scensim 091 W3)
            if path not in sys.path:
                sys.path.append(str(path))
        # files a component's params name (the fmu component's unit) are relative to the spec's
        # directory (scensim 091 W4)
        base = str(Path(self.spec_file).parent) if self.spec_file else None
        if self.component or model == "component":
            return components.for_spec(self.spec, seed=seed, component=self.component or None,
                                       base=base)
        return components.EcuComponent.from_calibration(self.ecu)

    @classmethod
    def load(cls, path, vehicle_overrides=None, sensor_overrides=None, ecu_overrides=None,
             component=None):
        import yaml

        path = Path(path)
        doc = yaml.safe_load(path.read_text()) or {}
        sensor_overrides = sensor_overrides or {}
        unknown = set(sensor_overrides) - set(doc.get("sensors") or {})
        if unknown:
            raise ValueError(f"{path}: override(s) for unknown sensor(s) {sorted(unknown)}")
        sensors = {}
        for name, s in (doc.get("sensors") or {}).items():
            s = dict(s)
            over = sensor_overrides.get(name) or {}
            bad = set(over) - set(SENSOR_OVERRIDES)
            if bad:
                raise ValueError(f"sensor {name}: cannot override {sorted(bad)}; "
                                 f"can: {', '.join(SENSOR_OVERRIDES)}")
            if "isaac" in over:
                s["isaac"] = {**(s.get("isaac") or {}), **over.pop("isaac")}
            s.update(over)
            core = {k: s.pop(k) for k in ("type", "enabled", "link", "frame", "topic")}
            if core["type"] == "camera" and not s.get("k"):
                # a camera rig written by hand may leave K out: the pinhole of its size and
                # field of view, as `just generate` writes it (CameraInfo refuses an empty K)
                from sim_vehicle_spec import spec as specmod

                s["k"] = specmod.camera_intrinsics(s["width"], s["height"], s["horizontal_fov"])
            t, q = tuple(s.pop("translation")), tuple(s.pop("quat"))
            isaac = dict(s.pop("isaac", {}) or {})
            if isaac.get("usd"):
                isaac["usd"] = _resolve(path.parent, isaac["usd"])
            sensors[name] = SensorRig(name=name, translation=t, quat=q, extra=s, isaac=isaac,
                                      **core)
        body = doc.get("body") or {}
        spec_hash = str(doc.get("spec_hash") or "")
        spec = spec_doc(path, doc.get("spec"), spec_hash)
        if component and (set(component) - {"entry_point", "params", "truth", "paths"}
                          or not component.get("entry_point")
                          or not isinstance(component.get("paths", []), list)):
            raise ValueError(f"component: {{entry_point: <name>, params: {{...}}, truth: "
                             f"{{<input>: {{latency_s, noise_std}}}}, paths: [<dir>, ...]}}, is "
                             f"{component!r}")
        return cls(name=doc.get("name", path.stem),
                   vehicle=VehicleParams.from_dict(doc.get("vehicle"), vehicle_overrides),
                   ecu=Calibration.from_spec(spec, ecu_overrides),
                   spec=spec, component=dict(component or {}),
                   box_center=tuple(body.get("box_center", (1.5, 0.0, 0.75))),
                   box_dims=tuple(body.get("box_dims", (4.8, 2.1, 1.5))),
                   catalogue_model=body.get("catalogue_model", ""),
                   ground_clearance=float(body.get("ground_clearance") or 0.0),
                   sensors=sensors, assumptions=list(doc.get("assumptions") or []),
                   spec_hash=spec_hash, path=str(path),
                   isaac_physics_hash=str(doc.get("isaac_physics_hash") or ""),
                   spec_file=str(spec_path(path, doc["spec"])) if doc.get("spec") else "")

    def of_type(self, kind, enabled_only=True):
        return [s for s in self.sensors.values()
                if s.type == kind and (s.enabled or not enabled_only)]


def _resolve(base, p):
    """A path a file names: environment variables expanded; relative to `base` (the naming
    file's directory) unless absolute."""
    import os

    p = os.path.expandvars(str(p))
    return p if Path(p).is_absolute() else str((Path(base) / p).resolve())


def package_share(package):
    """`<prefix>/share/<package>` of the first prefix on AMENT_PREFIX_PATH whose ament index
    lists the package, as ament_index_python finds it, without importing it (Isaac's Python may
    not have it); None when no prefix does."""
    import os

    for prefix in filter(None, os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep)):
        if (Path(prefix) / "share/ament_index/resource_index/packages" / package).is_file():
            return Path(prefix) / "share" / package
    return None


def spec_path(rig_path, spec):
    """The file of the spec a rig names: absolute; relative to the rig (a vehicle kept in
    another repository, `aib.gen --spec`); else `<package>/<path>`: under the checkout's
    `deps/` (scensim's own specs, at the commits aib pins), else in the installed package's
    share. Scensim issue 266: a copied install (a plain colcon build, the release tarball) has
    no `deps/` beside this module. The checkout comes first so that a workspace sourced on a
    checkout host (another, older install on AMENT_PREFIX_PATH) cannot hand it a stale spec."""
    p = Path(_resolve(Path(rig_path).parent, spec))
    if p.is_file():
        return p
    if (DEPS / spec).is_file():
        return DEPS / spec
    package, _, rest = str(spec).partition("/")
    share = package_share(package) if rest else None
    if share is not None and (share / rest).is_file():
        return share / rest
    return DEPS / spec  # not found: the error names the checkout's path, as before


def spec_doc(rig_path, spec, spec_hash):
    """The document of the spec a rig names (`spec_path`) as the body Isaac drives
    (`aib.gen.isaac_body`), refused when its spec_hash is not the rig's: the rig would be stale
    (`aib.gen`)."""
    from sim_vehicle_spec import spec as specmod

    from .gen import isaac_body

    if not spec:
        raise ValueError(f"{rig_path}: no spec (regenerate the rig: aib.gen)")
    path = spec_path(rig_path, spec)
    loaded = specmod.load(path)
    have = specmod.spec_hash(loaded)
    if spec_hash and have != spec_hash:
        raise ValueError(f"{rig_path}: generated from spec_hash {spec_hash[:12]}, but "
                         f"{path} is {have[:12]}: regenerate the rig (aib.gen)")
    return isaac_body(loaded).doc


# NDT's pose, which Autoware's EKF takes (and the lockstep waits for by default)
POSE_ESTIMATE_TOPIC = "/localization/pose_estimator/pose_with_covariance"
GROUND_TRUTH_DEFAULTS = {"topic": "/ground_truth/odom", "pose_estimate": False,
                         "covariance": [0.01, 0.0003]}


@dataclass
class EgoConfig:
    """A run of a rig: what scensim's `acb_ego.yaml` held, minus the vehicle itself."""

    rig: str = ""  # path, relative to this file
    # ROS domain of the ego's nodes; None (the key left out): ROS_DOMAIN_ID, else 0
    domain: int | None = None
    node_name: str = "isaac_vehicle"
    vehicle: dict = field(default_factory=dict)  # VehicleParams overrides, by field name
    ecu: dict = field(default_factory=dict)  # sim_vehicle_ecu.Calibration overrides, by name
    # the car's control component in place of its spec's (scensim roadmap 091):
    # {entry_point, params}; {}: the spec's
    component: dict = field(default_factory=dict)
    sensors: dict = field(default_factory=dict)  # sensor name -> overrides (SENSOR_OVERRIDES)
    # Where the vehicle takes Autoware's Control from. Another topic puts a node between
    # Autoware's command gate and the car (autoware-drift's drift_controller, scensim roadmap 057).
    control_topic: str = "/control/command/control_cmd"
    # The world waits for the ego's localizer before each frame (scensim roadmap 057; aib.ros):
    # {} off; {topic, timeout_s, max_misses} on, each defaulting to aib.ros.LOCKSTEP_DEFAULTS
    # (Autoware's NDT pose, 1 s, 3).
    lockstep: dict = field(default_factory=dict)
    # base_link's ground truth every frame (scensim roadmap 063 e): {} off; on, each key defaulting
    # to GROUND_TRUTH_DEFAULTS: Odometry in the map frame on `topic`, and with `pose_estimate`
    # the same pose as NDT's PoseWithCovarianceStamped (POSE_ESTIMATE_TOPIC, `covariance`:
    # position m^2, angle rad^2), so Autoware under the profile's ndt:=none drives on it.
    ground_truth: dict = field(default_factory=dict)
    # The ego's vehicle interface, its ROS face for the stack (scensim roadmap 091 W18;
    # aib.interfaces): {} Autoware's; {profile: ackermann | vesc, namespace, remap, limits (the
    # VESC driver's), wheelbase and frames (the ackermann odometry), publish_tf}
    vehicle_interface: dict = field(default_factory=dict)
    # The ego's body (aib.isaac.body; scensim's Isaac world server too): a vehicle catalogue entry
    # (a car's entry.json), relative to this file; empty: the box and cylinders show.
    body: str = ""
    # The GNSS receiver's error (scensim issue 195 A9; aib.sensing.GnssNoise): each key defaulting
    # to aib.sensing.GNSS_NOISE_DEFAULTS (an RTK fix: 2 cm east and north, 4 cm up, no bias,
    # a fresh seed, logged). {enabled: false} publishes the antenna's true position.
    gnss: dict = field(default_factory=dict)
    # The ECU's state as a JSON line per frame (aib.ecu_trace; scensim issue 222): a file,
    # relative to this file; empty: off.
    ecu_trace: str = ""

    @classmethod
    def load(cls, path):
        import yaml

        path = Path(path)
        doc = yaml.safe_load(path.read_text()) or {}
        if "clock_offset" in doc:
            raise ValueError(f"{path}: clock_offset is gone (scensim roadmap 051): "
                             "the ego stamps sim time + BASE_NS, and a stack that sees time go "
                             "back ends; remove the key")
        unknown = set(doc) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown key(s) {sorted(unknown)}")
        cfg = cls(**doc)
        if not cfg.rig:
            raise ValueError(f"{path}: no rig")
        import os

        # Paths are relative to this file (environment variables expand), so a config kept in
        # another repository names its own rig and body beside it.
        cfg.rig = _resolve(path.parent, cfg.rig)
        if cfg.body:
            cfg.body = _resolve(path.parent, cfg.body)
        if cfg.ecu_trace:
            cfg.ecu_trace = _resolve(path.parent, cfg.ecu_trace)
        if cfg.domain is None:
            cfg.domain = int(os.environ.get("ROS_DOMAIN_ID") or 0)
        from .interfaces import DriverLimits, interface_settings

        try:
            vi = interface_settings(cfg.vehicle_interface)
            DriverLimits(vi["limits"])
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
        if vi["profile"] != "autoware" and cfg.lockstep:
            raise ValueError(f"{path}: lockstep waits for Autoware's localizer; the "
                             f"{vi['profile']} vehicle interface has none: drop the lockstep")
        from .sensing import gnss_noise_settings

        try:
            cfg.gnss = gnss_noise_settings(cfg.gnss)
        except ValueError as e:
            raise ValueError(f"{path}: gnss: {e}") from None
        if cfg.ground_truth:
            unknown = set(cfg.ground_truth) - set(GROUND_TRUTH_DEFAULTS)
            if unknown:
                raise ValueError(f"{path}: ground_truth: unknown key(s) {sorted(unknown)}")
            cfg.ground_truth = {**GROUND_TRUTH_DEFAULTS, **cfg.ground_truth}
            locked = cfg.lockstep and cfg.lockstep.get("topic", POSE_ESTIMATE_TOPIC)
            if cfg.ground_truth["pose_estimate"] and locked == POSE_ESTIMATE_TOPIC:
                raise ValueError(f"{path}: ground_truth.pose_estimate publishes on "
                                 f"{POSE_ESTIMATE_TOPIC}, which the lockstep waits for: it would "
                                 "wait on itself; drop the lockstep or point it elsewhere")
        return cfg

    def load_rig(self):
        rig = Rig.load(self.rig, self.vehicle, self.sensors, self.ecu, self.component)
        for s in rig.of_type("gnss", enabled_only=False):
            s.noise = dict(self.gnss)
        return rig
