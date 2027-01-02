"""Bob blocking: right-hand grip, straight-line travel, vertical box impacts."""

from __future__ import annotations

import math

GRAVITY = 9.81
GRIP = 0.12
LIFT = 0.22
ARRIVE = 0.72
RELEASE = 0.78
HANDLE_HEIGHT = 0.095


def fall_keys(height, rest, seconds, bounce):
    """Piecewise ballistic arcs sampled at 120 Hz, including exact impact times."""
    if height < rest - 1e-6:
        raise ValueError("drop starts inside the support")
    keys = [(0.0, height)]
    elapsed = 0.0
    speed = 0.0
    while True:
        duration = (
            speed + math.sqrt(speed * speed + 2 * GRAVITY * max(0, height - rest))
        ) / GRAVITY
        if elapsed + duration > seconds + 1e-8:
            raise ValueError("drop does not settle within the shot")
        for i in range(1, math.ceil(duration * 120)):
            t = i / 120
            keys.append((elapsed + t, height + speed * t - GRAVITY * t * t / 2))
        elapsed += duration
        if duration > 0:
            keys.append((elapsed, rest))
        speed = bounce * (GRAVITY * duration - speed)
        height = rest
        if speed * speed / (2 * GRAVITY) < 0.001:
            break
    return keys


def _landing(stage, name, center, moving):
    """Find the highest stationary horizontal surface below the box footprint."""
    props = stage["props"]
    size = props[name]["size"]
    top = stage["height"]
    for other, item in props.items():
        if other in moving:
            continue
        pos, ext = item["center"], item["size"]
        if pos[2] - ext[2] / 2 >= center[2] + size[2] / 2:
            continue
        if all(abs(center[i] - pos[i]) < (size[i] + ext[i]) / 2 for i in (0, 1)):
            top = max(top, pos[2] + ext[2] / 2)
    return top + size[2] / 2


def plan_motion(shot, stage, cast, rigs, fps):
    """Resolve prop endpoints before publishing this shot's world state."""
    props = stage["props"]
    positions = dict(shot.prop_moves)
    held = set()
    for actor, role in shot.cast.items():
        info = cast[actor]
        if rigs[actor] != "biped":
            if role.carry or role.gait == "run":
                raise ValueError(f"{actor}: carrying and running require a biped")
            continue
        start = info["start"]
        end = role.end or start
        info.update(rig="biped", gait=role.gait, end=list(end))
        dx, dy, dz = (b - a for a, b in zip(start, end, strict=True))
        distance = math.hypot(dx, dy)
        if abs(dz) > 1e-6:
            raise ValueError(f"{actor}: biped paths require level ground")
        name = role.carry
        if not name:
            continue
        if name in held or name in positions:
            raise ValueError(f"{name}: only one carrier or prop_moves allowed")
        if name not in props or not props[name].get("handle"):
            raise ValueError(f"{name}: carry requires a declared prop with handle=true")
        held.add(name)
        item = props[name].copy()
        props[name] = item
        center = item["center"]
        grip = item["size"][2] / 2 + HANDLE_HEIGHT
        # The biped looks down -Y at rest. The right hand is on its -X side.
        right = (dy / distance, -dx / distance) if distance else (-1, 0)
        offset = [center[i] - start[i] for i in (0, 1)]
        if (
            math.dist(offset, [v * 0.36 for v in right]) > 0.08
            or not 0.89 <= center[2] + grip - start[2] <= 1.05
        ):
            raise ValueError(
                f"{name}: place handle 0.36 m to the actor's right and 0.89–1.05 m above the feet"
            )
        carried = start[2] + 1.105 - grip
        if carried < start[2] + item["size"][2] / 2:
            raise ValueError(f"{name}: prop too tall to carry")
        finish = [center[0] + dx, center[1] + dy, carried]
        info.update(carry=name, grip=grip)
        if name in shot.prop_drops:
            info["release_z"] = carried
        item["lift_z"] = carried
        item["end"] = finish
        positions[name] = (*finish[:2], center[2])

    if shot.prop_drops.keys() & shot.prop_moves.keys():
        raise ValueError("drop cannot also use prop_moves")
    moving = held | shot.prop_moves.keys() | shot.prop_drops.keys()
    for name in held:
        item = props[name]
        support = _landing(stage, name, item["end"], moving)
        if name not in shot.prop_drops and abs(support - item["center"][2]) > 1e-5:
            raise ValueError(
                f"{name}: place on a matching-height support or specify prop_drops"
            )
    for name, bounce in shot.prop_drops.items():
        if name not in props:
            raise ValueError(f"unknown drop prop {name}")
        item = props[name].copy()
        props[name] = item
        release = RELEASE if name in held else 0.0
        center = item.get("end", item["center"])
        rest = _landing(stage, name, center, moving)
        seconds = (shot.duration * fps - 1) / fps
        keys = fall_keys(center[2], rest, (1 - release) * seconds, bounce)
        item["fall"] = [(release + t / seconds, z) for t, z in keys]
        positions[name] = (*center[:2], rest)
    return positions


def _ramp(a, b):
    return f"ease(clamp((progress-{a})/{b - a:.8g},0,1))"


def travel():
    return f"clamp((progress-{LIFT})/{ARRIVE - LIFT:.8g},0,1)"


def prop_lines(i, item, xyz, color):
    """One center expression drives the box and the arm's IK target."""
    key = f"_parcel{i}"
    lines = []
    if "lift_z" in item:
        x, y, z = item["center"]
        a, b, h = item["end"]
        x = f"lerp({x},{a},{travel()})"
        y = f"lerp({y},{b},{travel()})"
        raised = f"lerp({z},{h},{_ramp(GRIP, LIFT)})"
        if "fall" not in item:
            raised = f"lerp({raised},{z},{_ramp(ARRIVE, RELEASE)})"
        xyz = [x, y, raised]
    if item.get("fall") and len(item["fall"]) > 1:
        keys = ",".join(f"({t:.12g},{z:.12g})" for t, z in item["fall"])
        xyz[2] = (
            f'keys(progress,[{keys}],ease="linear") if progress>={item["fall"][0][0]} else {xyz[2]}'
        )
    lines.append(f"{key} = ({','.join(xyz)})")
    sx, sy, sz = item["size"]
    shape = f"box({sx},{sy},{sz})"
    if item.get("handle"):
        h = sz / 2
        w = min(0.09, sx * 0.35)
        shape = f"join({shape}, tube([(-{w},0,{h}),(-{w},0,{h + HANDLE_HEIGHT}),({w},0,{h + HANDLE_HEIGHT}),({w},0,{h})],0.014,segs=8))"
    lines.append(
        f"prop_{i} = {shape} | move({key}) | mat(color={color}, roughness=0.7)"
    )
    return lines


def biped_lines(ident, role, color, prop_ids):
    """Articulated courier, 1.76 m tall. Model each part in rig rest coordinates."""
    prefix = "_" + ident
    rig, pose = prefix + "_rig", prefix + "_pose"
    lines = [f'{rig} = skeleton("biped",1.76)']
    start = role.get("start") or (0, 0, 0)
    end = role.get("end") or start
    distance = math.dist(start, end)
    gait = role.get("gait", "walk")
    if role.get("clips"):
        lines.insert(0, 'clips("idle","walk","run")')
        lines.append(f"{pose} = cycle({rig},clip)")
    elif distance:
        stride = 1.65 if gait == "run" else 1.04
        cycles = max(1, round(distance / stride))
        time = travel() if role.get("carry") else "progress"
        path = f"[{tuple(start)},{tuple(end)}]"
        lines.append(
            f'{pose} = cycle({rig},"{gait}",{cycles}*{time},stride={distance / cycles:.12g},path={path})'
        )
        heading = math.degrees(math.atan2(end[0] - start[0], start[1] - end[1]))
        origin = f"lerp({tuple(start)},{tuple(end)},{time})"
        rest = f'pose(cycle({rig},"idle",0),hips=(0,0,{heading}),move={origin})'
        lines.append(
            f"{pose} = keys({time},[(0,{rest}),(0.09,{pose}),(0.91,{pose}),(1,{rest})])"
        )
    else:
        lines.append(f'{pose} = pose(cycle({rig},"idle",progress),move={tuple(start)})')
    if role.get("carry"):
        box = f"_parcel{prop_ids[role['carry']]}"
        z = f"{box}[2]"
        if "release_z" in role:
            z = f"({z} if progress<{RELEASE} else {role['release_z']})"
        target = f"({box}[0],{box}[1],{z}+{role['grip']})"
        weight = f"{_ramp(0, GRIP)}*(1-{_ramp(RELEASE, 0.93)})"
        dx, dy = end[0] - start[0], end[1] - start[1]
        bend = (-dx / distance, -dy / distance, -0.35) if distance else (0, 1, -0.35)
        lines.append(
            f'{pose} = reach({pose},"hand_r",lerp(bone({pose},"hand_r"),{target},{weight}),bend={bend})'
        )

    dark = '"#20334a"'
    accent = '"#f2d69e"'

    def part(name, bone, shape, material):
        lines.append(
            f'{ident}_{name} = {shape} | bind({pose},"{bone}") | smooth(50) | mat(color={material},roughness=0.58)'
        )

    def ball(at, r):
        return f"sphere({r},at={at},segs=12,rings=8)"

    def tube(a, b, r1, r2):
        return f"tube([{a},{b}],[{r1},{r2}],segs=12)"

    part(
        "waist",
        "hips",
        "sphere(1,segs=16,rings=10) | scale(0.168,0.112,0.13) | move(0,0,0.94)",
        dark,
    )
    part(
        "jacket",
        "spine",
        "tube([(0,0,0.95),(0,0,1.13),(0,0,1.26)],[0.16,0.15,0.19],segs=16) | scale(1,0.74,1)",
        color,
    )
    part(
        "chest",
        "chest",
        "tube([(0,0,1.16),(0,0,1.38),(0,0,1.45)],[0.175,0.211,0.155],segs=16) | scale(1,0.72,1)",
        color,
    )
    part(
        "stripe",
        "chest",
        "cyl(0.207,0.038,segs=20) | scale(1,0.74,1) | move(0,0,1.33)",
        accent,
    )
    part("collar", "neck", "cyl(0.082,0.14) | move(0,0,1.485)", dark)
    part(
        "head",
        "head",
        "sphere(1,segs=20,rings=12) | scale(0.119,0.123,0.14) | move(0,-0.012,1.62)",
        accent,
    )
    part(
        "visor",
        "head",
        "sphere(1,segs=20,rings=12) | scale(0.117,0.075,0.059) | move(0,-0.079,1.625)",
        dark,
    )
    part(
        "cap",
        "head",
        "join(sphere(1) | scale(0.132,0.143,0.085) | move(0,0,1.701),cyl(0.144,0.021) | move(0,-0.029,1.693))",
        color,
    )
    for side, sign in (("l", 1), ("r", -1)):
        hip = (0.088 * sign, 0, 0.924)
        knee = (0.092 * sign, -0.007, 0.502)
        foot = (0.095 * sign, 0.011, 0.079)
        arm = (0.185 * sign, 0, 1.44)
        elbow = (0.396 * sign, 0.007, 1.19)
        hand = (0.551 * sign, -0.018, 0.984)
        for joint, a, b, r1, r2, mat in [
            ("arm", arm, elbow, 0.078, 0.058, color),
            ("forearm", elbow, hand, 0.06, 0.045, color),
            ("thigh", hip, knee, 0.091, 0.067, dark),
            ("shin", knee, foot, 0.067, 0.048, dark),
        ]:
            name = joint + "_" + side
            part(name, name, f"join({ball(a, r1)},{tube(a, b, r1, r2)})", mat)
        part("glove_" + side, "hand_" + side, ball(hand, 0.061), dark)
        part(
            "boot_" + side,
            "foot_" + side,
            f"box(0.125,0.244,0.104) | bevel(all,0.026,segs=2) | move({0.095 * sign},-0.044,0.055)",
            dark,
        )
    return lines
