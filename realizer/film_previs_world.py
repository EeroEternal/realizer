"""Resolve Bob blocking in shot order, with independently restorable scene states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .film_previs_motion import plan_motion
from .film_previs_sets import build_set
from .film_project import PrevisSet, PrevisWorld, Project, SceneState


@dataclass
class WorldShot:
    scene: str | None
    previous: int | None
    stage: dict
    cast: dict
    after: SceneState


def plan_world(project: Project, fps: int = 24) -> tuple[PrevisWorld, list[WorldShot]]:
    """Plan without modifying the project or committing any unrendered shot."""
    initial = (
        project.previs_initial.model_copy(deep=True)
        if project.previs_initial
        else PrevisWorld(version=1)
    )
    slots = initial.actor_slots
    next_slot = max(slots.values(), default=-1) + 1
    for name, actor in project.actors.items():
        initial.rigs[name] = actor.previs_rig or initial.rigs.get(name, "marker")
        if name not in slots:
            slots[name] = next_slot
            next_slot += 1

    steps = []
    latest = {}
    layouts = {}
    for i, (shot, anchor) in enumerate(
        zip(project.shots, project.anchor_shots(), strict=True), 1
    ):
        name = shot.scene
        previous = latest.get(name) if name else anchor
        prior = steps[previous - 1].after if previous else initial.scenes.get(name)
        if previous:
            base = layouts[previous]
        elif prior is None:
            definition = project.scenes[name].previs_set if name else PrevisSet()
            text = project.scenes[name].setting if name else shot.prompt
            base = build_set(text, definition)
            prior = SceneState(layout=base["layout"], props=definition.props)
        else:
            if name:
                definition = project.scenes[name].previs_set
                if definition.layout not in ("auto", prior.layout) or (
                    definition.props and definition.props != prior.props
                ):
                    raise ValueError(
                        f"scene {name}: imported layout or props conflict with project"
                    )
            base = build_set("", PrevisSet(layout=prior.layout, props=prior.props))

        layouts[i] = base
        props = base["props"].copy()
        stage = {**base, "props": props}
        unknown = (prior.positions.keys() | shot.prop_moves.keys()) - props.keys()
        if unknown:
            raise ValueError(f"shot {i}: unknown prop(s) {sorted(unknown)}")
        for prop, pos in prior.positions.items():
            props[prop] = {**props[prop], "center": list(pos)}
        for prop, end in shot.prop_moves.items():
            props[prop] = {**props[prop], "end": list(end)}

        actors = dict(prior.actors)
        cast = {}
        for actor, role in shot.cast.items():
            start = (
                role.start if role.start is not None else actors.get(actor, (0, 0, 0))
            )
            cast[actor] = {"start": list(start), "slot": slots[actor]}
            actors[actor] = role.end or start
        positions = plan_motion(shot, stage, cast, initial.rigs, fps)
        after = prior.model_copy(
            update={
                "actors": actors,
                "positions": {**prior.positions, **positions},
            }
        )
        steps.append(WorldShot(name, previous, stage, cast, after))
        if name:
            latest[name] = i
    return initial, steps


def record_shot(world: PrevisWorld, step: WorldShot, folder: Path, save) -> None:
    """Only publish state for shots Bob rendered successfully."""
    if step.scene:
        world.scenes[step.scene] = step.after
    save(
        folder / "world.json",
        {
            "scene": step.scene,
            "previous_shot": step.previous,
            "after": step.after.model_dump(mode="json"),
        },
    )
    save(folder.parent / "world" / "state.json", world.model_dump(mode="json"))


def prepare_world(project: Project, output: Path, executable: str, save, fps: int = 24):
    """Export each scene's fixed geometry once and movable pieces at local origin."""
    import subprocess
    from tempfile import TemporaryDirectory

    from .film_previs_bob import find_bob, geometry_lines

    world, steps = plan_world(project, fps)
    directory = output / "world"
    directory.mkdir(exist_ok=True)
    bob = find_bob(executable)

    def asset(stem, lines):
        script = directory / f"{stem}.pipe"
        script.write_text("\n".join(lines) + "\n", encoding="utf8")
        with TemporaryDirectory(dir=directory) as temp:
            glb = Path(temp) / f"{stem}.glb"
            subprocess.run(
                [bob, "eval", "--scene", "--out", str(glb), str(script)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            glb.replace(directory / glb.name)
        return glb.name

    manifest = {"actors": {}, "sets": {}, "shots": []}
    for name in project.actors:
        slot = world.actor_slots[name]
        rig = world.rigs[name]
        lines = geometry_lines(
            {}, {name: {"slot": slot, "rig": rig, "clips": True}}, floor=False
        )
        manifest["actors"][name] = asset(f"actor-{slot:03}", lines)

    movable = {}
    for number, step in enumerate(steps, 1):
        key = (
            manifest["shots"][step.previous - 1]
            if step.previous
            else f"set-{number:03}"
        )
        manifest["shots"].append(key)
        movable.setdefault(key, set()).update(
            step.after.props.keys() | step.after.positions.keys()
        )
    for key, step in zip(manifest["shots"], steps, strict=True):
        if key in manifest["sets"]:
            continue
        props = step.stage["props"]
        fixed = {k: v for k, v in props.items() if k not in movable[key]}
        lines = geometry_lines({**step.stage, "props": fixed}, {})
        entry = {"scene": step.scene, "background": asset(key, lines), "props": {}}
        for i, name in enumerate(sorted(movable[key])):
            prop = props[name]
            local = {
                "center": [0, 0, 0],
                "size": prop["size"],
                "color": prop["color"],
                "handle": prop.get("handle", False),
            }
            lines = geometry_lines({"props": {name: local}}, {}, floor=False)
            entry["props"][name] = asset(f"{key}-prop-{i:03}", lines)
        manifest["sets"][key] = entry
    save(directory / "manifest.json", manifest)
    save(directory / "state.json", world.model_dump(mode="json"))
    return world, steps
