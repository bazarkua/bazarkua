"""The horse: skeleton, gallop, soft body shapes and light. Knows nothing about characters."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# numba compiles the ray marcher; plain numpy would need minutes per frame.
from numba import njit, prange

# CubicSpline draws smooth loops through the key poses.
from scipy.interpolate import CubicSpline

# Units: 1.0 is the height of the horse at the withers (the top of the shoulders).
# x points where the horse runs, y points up, z points to the viewer.
# Bone angles are measured from straight down, in degrees, and grow forward.

Vec = np.ndarray

# When each hoof lands, as a part of the stride. Each hoof stays down for STANCE of the stride.
# After the leading fore leg leaves at 0.76, all four legs are in the air until 1.0.
TOUCHDOWN = {"hind_far": 0.0, "hind_near": 0.13, "fore_far": 0.36, "fore_near": 0.52}
STANCE = 0.24
# How far the ground moves in one stride.
GROUND_SPEED = 3.0

FORE_LENGTHS = {"scapula": 0.29, "humerus": 0.185, "radius": 0.265, "cannon": 0.195, "pastern": 0.085}
HIND_LENGTHS = {"femur": 0.25, "tibia": 0.275, "cannon": 0.265, "pastern": 0.085}
HOOF_LENGTH = 0.052

# Key poses of one leg over its own cycle: 0 is landing, 0.24 is push-off, the rest is the swing.
FORE_PHASE = [0.00, 0.12, 0.24, 0.34, 0.46, 0.60, 0.74, 0.88]
FORE_KEYS = {
    "scapula": [42, 34, 28, 28, 33, 40, 44, 45],
    "humerus": [-20, -45, -56, -60, -48, -28, -12, -10],
    "radius": [33, 0, -28, -27, 8, 50, 66, 54],
    "cannon": [32, -2, -34, -92, -112, -66, 4, 49],
    "pastern": [46, 66, -14, -128, -168, -128, -24, 44],
}
HIND_PHASE = [0.00, 0.12, 0.24, 0.34, 0.46, 0.60, 0.74, 0.88]
HIND_KEYS = {
    "femur": [57, 32, 9, 2, 18, 44, 60, 65],
    "tibia": [5, -29, -42, -62, -78, -64, -38, -8],
    "cannon": [38, 1, -34, -70, -48, 12, 44, 55],
    "pastern": [48, 66, -12, -108, -118, -52, 4, 44],
}


# One soft body shape: a rounded cone from a to b.
@dataclass
class Cone:
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    radius_a: float
    radius_b: float
    # How softly it melts into the shapes before it.
    blend: float
    # Above 1 the shape is thinner from left to right than it is tall.
    flat: float = 1.0


@dataclass
class Pose:
    # Shapes of the trunk, neck and head, then one list for each leg.
    body: list[Cone]
    legs: list[list[Cone]]
    # Points where hair grows: from the poll down the neck to the withers.
    crest: Vec
    dock: Vec
    dock_direction: float
    eye: Vec
    nostril: Vec
    ears: tuple[Vec, Vec]
    hooves: dict[str, Vec]


def loop_spline(phases: Sequence[float], values: Sequence[float]) -> CubicSpline:
    return CubicSpline([*phases, 1.0], [*values, values[0]], bc_type="periodic")


FORE_CURVES = {bone: loop_spline(FORE_PHASE, keys) for bone, keys in FORE_KEYS.items()}
HIND_CURVES = {bone: loop_spline(HIND_PHASE, keys) for bone, keys in HIND_KEYS.items()}


# A sine wave over the stride that is highest at `peak`.
def wave(t: float, peak: float) -> float:
    return float(np.cos(2 * np.pi * (t - peak)))


def bone(angle: float, length: float) -> Vec:
    radians = np.radians(angle)
    return np.array([np.sin(radians), -np.cos(radians)]) * length


def turn(point: Vec, pivot: Vec, degrees: float) -> Vec:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    x, y = point - pivot
    return pivot + np.array([c * x - s * y, s * x + c * y])


# Bends the two bones between `root` and `target` like a knee. `side` is +1 when the joint
# goes forward (knee) and -1 when it goes back (hock).
def two_bone(root: Vec, target: Vec, upper: float, lower: float, side: int) -> tuple[Vec, Vec]:
    reach = target - root
    distance = float(np.hypot(*reach))
    # Close to full stretch the limit is soft, because a hard stop makes the joint snap.
    soft = 0.004
    limited = upper + lower - soft * float(np.logaddexp(0.0, (upper + lower - distance) / soft))
    direction = reach / distance
    end = root + direction * limited
    along = (upper**2 - lower**2 + limited**2) / (2 * limited)
    out = np.sqrt(max(upper**2 - along**2, 0.0))
    normal = np.array([-direction[1], direction[0]])
    return root + direction * along + normal * out * side, end


# Where the trunk is and how the spine bends at time t of the stride.
@dataclass
class Trunk:
    t: float

    def __post_init__(self) -> None:
        self.lift = 0.028 * wave(self.t, 0.88) - 0.020
        self.pitch = 5.5 * wave(self.t, 0.12)
        # The pelvis tucks under while the hind legs reach forward and opens when they push.
        self.tuck = 6.0 * wave(self.t, 0.93) + 3.0
        self.centre = np.array([0.0, 0.78])

    def place(self, x: float, y: float) -> Vec:
        point = np.array([x, y])
        bend = np.clip((-0.06 - x) / 0.26, 0.0, 1.0)
        bend = bend * bend * (3 - 2 * bend)
        point = turn(point, np.array([-0.14, 0.86]), self.tuck * bend)
        point = turn(point, self.centre, self.pitch)
        return point + np.array([0.0, self.lift])


def leg_points(trunk: Trunk, name: str, phase: float) -> list[Vec]:
    fore = name.startswith("fore")
    curves = FORE_CURVES if fore else HIND_CURVES
    angle = {bone_name: float(curve(phase)) for bone_name, curve in curves.items()}
    if fore:
        blade = trunk.place(0.235, 0.925)
        shoulder = blade + bone(angle["scapula"] + trunk.pitch, FORE_LENGTHS["scapula"])
        root = shoulder + bone(angle["humerus"], FORE_LENGTHS["humerus"])
        upper, lower, lengths, side = "radius", "cannon", FORE_LENGTHS, 1
        start = [blade, shoulder, root]
    else:
        hip = trunk.place(-0.375, 0.825)
        root = hip + bone(angle["femur"], HIND_LENGTHS["femur"])
        upper, lower, lengths, side = "tibia", "cannon", HIND_LENGTHS, -1
        start = [hip, root]
    fetlock = root + bone(angle[upper], lengths[upper]) + bone(angle[lower], lengths[lower])
    pastern = bone(angle["pastern"], lengths["pastern"])
    return [*start, fetlock, pastern, np.array([lengths[upper], lengths[lower], side])]


# The hoof points along the pastern, but lies flat on the ground while it carries weight.
def hoof_direction(pastern: Vec, phase: float) -> Vec:
    along = pastern / np.hypot(*pastern)
    flat = np.array([0.62, -0.78])
    weight = np.clip(1.0 - max(phase - 0.17, 0.0) / 0.07, 0, 1) if phase < 0.5 else np.clip((phase - 0.90) / 0.10, 0, 1)
    mixed = along * (1 - weight) + flat * weight
    return mixed / np.hypot(*mixed)


# Finds how far the key pose misses the ground, so the leg can be corrected.
# While the hoof is down it must stay on the ground and move back at the speed of the ground.
def ground_error(name: str, phase: float) -> Vec:
    trunk = Trunk((TOUCHDOWN[name] + phase) % 1.0)
    *_, fetlock, pastern, _ = leg_points(trunk, name, phase)
    hoof = fetlock + pastern + hoof_direction(pastern, phase) * HOOF_LENGTH
    middle_x = 0.325 if name.startswith("fore") else -0.31
    target = np.array([middle_x + GROUND_SPEED * (STANCE / 2 - phase), 0.0])
    return target - hoof


def solve_leg(name: str, t: float) -> dict[str, Vec]:
    phase = (t - TOUCHDOWN[name]) % 1.0
    trunk = Trunk(t)
    *start, fetlock, pastern, (upper, lower, side) = leg_points(trunk, name, phase)
    if phase <= STANCE:
        shift = ground_error(name, phase)
    else:
        # In the air the correction fades out after push-off and comes back before landing.
        after = np.clip(1 - (phase - STANCE) / 0.16, 0, 1)
        before = np.clip(1 - (1 - phase) / 0.16, 0, 1)
        shift = ground_error(name, STANCE) * after**2 * (3 - 2 * after) + ground_error(name, 0.0) * before**2 * (3 - 2 * before)
    if name.startswith("fore"):
        # A horse has no collar bone: the trunk hangs between the shoulder blades in a sling of muscle.
        # So the blade slides up and down, and the leg stays straight while it carries the weight.
        start = [point + np.array([0.0, shift[1]]) for point in start]
    middle, fetlock = two_bone(start[-1], fetlock + shift, upper, lower, int(side))
    coronet = fetlock + pastern
    toe = coronet + hoof_direction(pastern, phase) * HOOF_LENGTH
    names = ["blade", "shoulder", "elbow"] if name.startswith("fore") else ["hip", "stifle"]
    joints = dict(zip(names, start, strict=True))
    joints["knee" if name.startswith("fore") else "hock"] = middle
    joints.update(fetlock=fetlock, coronet=coronet, toe=toe)
    return joints


def cone(a: Vec, b: Vec, radius_a: float, radius_b: float, blend: float, z: float = 0.0, flat: float = 1.0) -> Cone:
    return Cone((float(a[0]), float(a[1]), z), (float(b[0]), float(b[1]), z), radius_a, radius_b, blend, flat)


def mix(a: Vec, b: Vec, amount: float) -> Vec:
    return a + (b - a) * amount


# A smooth tube along a chain of points, used for limbs, trunk, neck and head.
def tube(points: list[Vec], radii: list[float], z: float = 0.0, flat: float = 1.0, first_blend: float = 0.02) -> list[Cone]:
    shapes = []
    for i in range(len(points) - 1):
        blend = first_blend if i == 0 else 0.004
        shapes.append(cone(points[i], points[i + 1], radii[i], radii[i + 1], blend, z, flat))
    return shapes


# A wedge: narrow under the pastern, wide at the sole, with a heel behind the toe.
def hoof(j: dict[str, Vec], radius: float, z: float) -> list[Cone]:
    down = j["toe"] - j["coronet"]
    heel = np.array([down[1], -down[0]])
    sole = mix(j["coronet"], j["toe"], 0.62)
    return [
        cone(j["coronet"], sole, radius, 0.029, 0.003, z),
        cone(sole + down * 0.10, sole + heel * 0.62 - down * 0.05, 0.022, 0.018, 0.004, z),
    ]


def fore_leg(j: dict[str, Vec], z: float) -> list[Cone]:
    forearm, cannon = j["knee"] - j["elbow"], j["fetlock"] - j["knee"]
    front = np.array([-forearm[1], forearm[0]]) / np.hypot(*forearm)
    back = np.array([cannon[1], -cannon[0]]) / np.hypot(*cannon)
    return [
        # Shoulder blade, the triceps behind it, and the upper arm.
        cone(mix(j["blade"], j["shoulder"], 0.35), mix(j["blade"], j["shoulder"], 0.95), 0.050, 0.068, 0.012, z * 1.05, 1.5),
        cone(mix(j["blade"], j["elbow"], 0.55), mix(j["blade"], j["elbow"], 0.95), 0.070, 0.056, 0.008, z * 1.05, 1.3),
        cone(j["shoulder"], j["elbow"], 0.066, 0.056, 0.008, z * 1.0, 1.2),
        *tube(
            [
                j["elbow"],
                mix(j["elbow"], j["knee"], 0.25) + front * 0.006,
                mix(j["elbow"], j["knee"], 0.60) + front * 0.003,
                mix(j["elbow"], j["knee"], 0.90),
                j["knee"] + front * 0.004,
                mix(j["knee"], j["fetlock"], 0.18),
                mix(j["knee"], j["fetlock"], 0.55),
                mix(j["knee"], j["fetlock"], 0.86),
                j["fetlock"] + back * 0.005,
                mix(j["fetlock"], j["coronet"], 0.55),
                j["coronet"],
            ],
            [0.058, 0.056, 0.040, 0.0300, 0.0325, 0.0255, 0.0225, 0.0240, 0.0290, 0.0230, 0.0265],
            z,
            first_blend=0.015,
        ),
        *hoof(j, 0.0275, z),
    ]


def hind_leg(j: dict[str, Vec], buttock: Vec, flank: Vec, z: float) -> list[Cone]:
    shin, cannon = j["hock"] - j["stifle"], j["fetlock"] - j["hock"]
    back = np.array([shin[1], -shin[0]]) / np.hypot(*shin)
    behind = np.array([cannon[1], -cannon[0]]) / np.hypot(*cannon)
    heel = j["hock"] - cannon / np.hypot(*cannon) * 0.040 + behind * 0.018
    return [
        # Thigh, the hamstrings from the buttock to the shin, and the front of the thigh.
        cone(j["hip"], mix(j["hip"], j["stifle"], 0.8), 0.112, 0.086, 0.012, z * 0.78, 1.15),
        cone(buttock, mix(j["stifle"], j["hock"], 0.30), 0.084, 0.052, 0.014, z * 0.85, 1.0),
        cone(mix(j["hip"], j["stifle"], 0.45), j["stifle"], 0.092, 0.060, 0.012, z * 0.92, 1.1),
        # The fold of skin that joins the knee of the hind leg to the belly.
        cone(flank, j["stifle"], 0.055, 0.050, 0.03, z * 0.60, 1.2),
        *tube(
            [
                j["stifle"],
                mix(j["stifle"], j["hock"], 0.25) + back * 0.010,
                mix(j["stifle"], j["hock"], 0.55) + back * 0.004,
                mix(j["stifle"], j["hock"], 0.85),
                j["hock"],
                mix(j["hock"], j["fetlock"], 0.18),
                mix(j["hock"], j["fetlock"], 0.55),
                mix(j["hock"], j["fetlock"], 0.88),
                j["fetlock"] + behind * 0.005,
                mix(j["fetlock"], j["coronet"], 0.55),
                j["coronet"],
            ],
            [0.060, 0.058, 0.043, 0.0310, 0.0335, 0.0285, 0.0240, 0.0250, 0.0300, 0.0240, 0.0275],
            z,
            first_blend=0.015,
        ),
        # The tendon and the point of the hock give the hind leg its sharp angle.
        cone(mix(j["stifle"], j["hock"], 0.55) + back * 0.022, heel, 0.012, 0.018, 0.010, z),
        cone(heel, mix(j["hock"], j["fetlock"], 0.20) + behind * 0.004, 0.018, 0.022, 0.008, z),
        *hoof(j, 0.0285, z),
    ]


# Outline of the trunk from the breast to the buttock: x, top and bottom.
TRUNK_OUTLINE = np.array(
    [
        (0.420, 0.830, 0.660),
        (0.350, 0.905, 0.600),
        (0.250, 0.965, 0.560),
        (0.140, 0.980, 0.545),
        (0.020, 0.962, 0.548),
        (-0.100, 0.954, 0.572),
        (-0.210, 0.960, 0.615),
        (-0.310, 0.966, 0.665),
        (-0.400, 0.945, 0.715),
        (-0.465, 0.900, 0.750),
    ]
)
# The head seen along its own axis: distance from the poll, offset above the axis, radius.
SKULL = [(0.0, 0.0, 0.060), (0.06, 0.004, 0.067), (0.12, 0.005, 0.064), (0.18, 0.004, 0.056)]
NOSE = [(0.25, 0.002, 0.0460), (0.31, -0.002, 0.0410), (0.350, -0.006, 0.0430), (0.380, -0.014, 0.0360)]
JAW = [(0.065, -0.044, 0.056), (0.115, -0.050, 0.062), (0.170, -0.042, 0.047), (0.24, -0.030, 0.033)]
LIP = [(0.30, -0.030, 0.0280), (0.350, -0.040, 0.0240)]


def pose_at(t: float) -> Pose:
    trunk = Trunk(t)
    # Reading the outline as a smooth curve avoids a visible kink at every station.
    outline = CubicSpline(np.arange(len(TRUNK_OUTLINE)), TRUNK_OUTLINE)
    stations = outline(np.linspace(0, len(TRUNK_OUTLINE) - 1, 19))
    body = tube(
        [trunk.place(x, (top + bottom) / 2) for x, top, bottom in stations],
        [(top - bottom) / 2 for _, top, bottom in stations],
        flat=1.30,
    )
    # Withers: the ridge between the shoulders.
    body.append(cone(trunk.place(0.27, 0.945), trunk.place(-0.02, 0.935), 0.038, 0.020, 0.04, flat=1.3))

    # The neck reaches forward and down when the fore legs carry the weight, and rises again after it.
    neck_angle = np.radians(34.0 + 6.0 * wave(t, 0.12))
    base = trunk.place(0.275, 0.800)
    poll = base + np.array([np.cos(neck_angle), np.sin(neck_angle)]) * 0.535
    # The middle control point sits above the straight line and gives the crest its arch.
    bow = mix(base, poll, 0.55) + np.array([-np.sin(neck_angle), np.cos(neck_angle)]) * 0.050
    steps = np.linspace(0, 1, 10)
    neck = [(1 - s) ** 2 * base + 2 * s * (1 - s) * bow + s**2 * poll for s in steps]
    neck_radii = CubicSpline([0, 0.25, 0.5, 0.75, 1], [0.185, 0.150, 0.118, 0.092, 0.070])(steps)
    body += tube(neck, list(neck_radii), flat=1.45)

    # The long muscle from the head to the shoulder. Its lower edge is the groove of the throat.
    shoulder = trunk.place(0.375, 0.735)
    along = [mix(neck[8], shoulder, amount) for amount in (0.0, 0.35, 0.7, 1.0)]
    body += tube(along, [0.040, 0.052, 0.064, 0.060], z=0.060, flat=1.2, first_blend=0.010)

    head_angle = np.radians(-33.0 + 5.0 * wave(t, 0.20))
    axis = np.array([np.cos(head_angle), np.sin(head_angle)])
    up = np.array([-axis[1], axis[0]])

    def head(along: float, above: float) -> Vec:
        return poll + axis * along + up * above

    body += tube([head(a, b) for a, b, _ in SKULL + NOSE], [r for *_, r in SKULL + NOSE], flat=1.15)
    body += tube([head(a, b) for a, b, _ in JAW + LIP], [r for *_, r in JAW + LIP], flat=1.25, first_blend=0.01)
    for side in (-1, 1):
        root, tip = head(0.004, 0.045), head(-0.092 + 0.010 * side, 0.150)
        middle = mix(root, tip, 0.45)
        body.append(Cone((root[0], root[1], 0.034 * side), (middle[0], middle[1], 0.040 * side), 0.026, 0.0310, 0.006))
        body.append(Cone((middle[0], middle[1], 0.040 * side), (tip[0], tip[1], 0.043 * side), 0.0310, 0.006, 0.002))

    # The crest line, a little inside the top of the neck so the hair grows out of it.
    crest = [head(0.045, 0.058), head(0.0, 0.056)]
    for i in range(len(neck) - 2, -1, -1):
        step = neck[i + 1] - neck[i]
        normal = np.array([-step[1], step[0]]) / np.hypot(*step)
        crest.append(neck[i] + normal * neck_radii[i] * 0.94)

    legs, hooves = [], {}
    for name in TOUCHDOWN:
        z = 0.105 if name.endswith("near") else -0.105
        joints = solve_leg(name, t)
        legs.append(
            fore_leg(joints, z)
            if name.startswith("fore")
            else hind_leg(joints, trunk.place(-0.450, 0.815), trunk.place(-0.190, 0.690), z)
        )
        hooves[name] = joints["toe"]
    return Pose(
        body=body,
        legs=legs,
        crest=np.array(crest),
        dock=trunk.place(-0.500, 0.900),
        dock_direction=trunk.pitch + trunk.tuck,
        eye=head(0.105, 0.030),
        nostril=head(0.352, 0.004),
        ears=(head(-0.01, 0.07), head(-0.085, 0.14)),
        hooves=hooves,
    )


def pack(cones: list[Cone]) -> np.ndarray:
    return np.array([[*c.a, *c.b, c.radius_a, c.radius_b, c.blend, c.flat] for c in cones], dtype=np.float64)


# Distance from a point to one group of cones that melt into each other.
# Smooth union by Inigo Quilez: https://iquilezles.org/articles/smin/
@njit(cache=True, fastmath=True)
def group_distance(cones, first, last, x, y, z):
    total = 1e9
    for i in range(first, last):
        c = cones[i]
        flat = c[9]
        px, py, pz = x - c[0], y - c[1], (z - c[2]) * flat
        bx, by, bz = c[3] - c[0], c[4] - c[1], (c[5] - c[2]) * flat
        length = bx * bx + by * by + bz * bz
        h = 0.0
        if length > 1e-12:
            h = min(max((px * bx + py * by + pz * bz) / length, 0.0), 1.0)
        dx, dy, dz = px - bx * h, py - by * h, pz - bz * h
        d = np.sqrt(dx * dx + dy * dy + dz * dz) - (c[6] + (c[7] - c[6]) * h)
        k = c[8] * 4
        overlap = max(k - abs(total - d), 0.0) / k
        total = min(total, d) - overlap * overlap * k * 0.25
    return total


# Every leg melts into the body, but the legs do not melt into each other.
@njit(cache=True, fastmath=True)
def scene_distance(cones, starts, x, y, z):
    body = group_distance(cones, starts[0], starts[1], x, y, z)
    best = body
    k = 0.012 * 4
    for g in range(1, len(starts) - 1):
        d = group_distance(cones, starts[g], starts[g + 1], x, y, z)
        overlap = max(k - abs(body - d), 0.0) / k
        best = min(best, min(body, d) - overlap * overlap * k * 0.25)
    return best


# Marches one straight ray into the scene for every pixel (sphere tracing, orthographic camera).
# Returns depth (nan where there is no horse), the surface normal and a soft shadow in the folds.
@njit(parallel=True, cache=True, fastmath=False)
def march(cones, starts, xs, ys, right, up, towards):
    rows, cols = len(ys), len(xs)
    out = np.full((rows, cols, 5), np.nan)
    for r in prange(rows):
        for c in range(cols):
            ox = right[0] * xs[c] + up[0] * ys[r]
            oy = right[1] * xs[c] + up[1] * ys[r]
            oz = right[2] * xs[c] + up[2] * ys[r]
            depth = 0.9
            hit = False
            for _ in range(90):
                d = scene_distance(cones, starts, ox + towards[0] * depth, oy + towards[1] * depth, oz + towards[2] * depth)
                if d < 0.0006:
                    hit = True
                    break
                depth -= d * 0.75
                if depth < -0.9:
                    break
            if not hit:
                continue
            x, y, z = ox + towards[0] * depth, oy + towards[1] * depth, oz + towards[2] * depth
            e = 0.003
            nx = scene_distance(cones, starts, x + e, y, z) - scene_distance(cones, starts, x - e, y, z)
            ny = scene_distance(cones, starts, x, y + e, z) - scene_distance(cones, starts, x, y - e, z)
            nz = scene_distance(cones, starts, x, y, z + e) - scene_distance(cones, starts, x, y, z - e)
            size = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
            nx, ny, nz = nx / size, ny / size, nz / size
            closed = 0.0
            for i in range(1, 5):
                reach = 0.018 * i
                closed += (reach - scene_distance(cones, starts, x + nx * reach, y + ny * reach, z + nz * reach)) / (1.6**i)
            out[r, c, 0] = depth
            out[r, c, 1], out[r, c, 2], out[r, c, 3] = nx, ny, nz
            out[r, c, 4] = max(0.0, 1.0 - 11.0 * closed)
    return out


# Turns the pose into depth, normals and folds for a grid of points on the picture.
def trace(pose: Pose, xs: Vec, ys: Vec, yaw: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    groups = [pose.body, *pose.legs]
    starts = np.cumsum([0, *(len(g) for g in groups)])
    cones = np.concatenate([pack(g) for g in groups])
    a, b = np.radians(yaw), np.radians(pitch)
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    towards = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    up = np.cross(towards, right)
    return march(cones, starts, xs, ys, right, up, towards)
