"""Small Z-up blocking sets shared by shots, independent of model providers."""

import re

from .film_project import PrevisProp, PrevisSet

_LAYOUTS = {
    "pier": r"\b(?:pier|wharf|harbou?r|dock|ferry|quay)\b|码头|港口|渡轮|栈桥",
    "street": r"\b(?:street|avenue|sidewalk|alley|boulevard)\b|街道|街头|小巷|马路",
    "room": r"\b(?:room|bedroom|kitchen|office|apartment|cafe|interior)\b|房间|客厅|厨房|办公室|室内|咖啡馆",
}


def build_set(text: str, spec: PrevisSet) -> dict:
    layout = spec.layout
    if layout == "auto":
        layout = next(
            (
                name
                for name, pattern in _LAYOUTS.items()
                if re.search(pattern, text, re.IGNORECASE)
            ),
            "studio",
        )
    props = {}

    def box(name, center, size, color):
        props[name] = PrevisProp(center=center, size=size, color=color)

    floor, height = (0.45, 0.45, 0.45), 0
    dark = (0.1, 0.16, 0.24)
    if layout == "pier":
        floor, height = (0.09, 0.28, 0.35), -0.45
        box("deck", (0, 0, -0.1), (14, 2.8, 0.2), (0.55, 0.36, 0.2))
        box("rail", (0, 1.25, 0.98), (14, 0.07, 0.07), dark)
        for i in range(11):
            box(f"post{i}", (i * 1.35 - 6.75, 1.25, 0.5), (0.09, 0.09, 1), dark)
    elif layout == "street":
        floor = (0.19, 0.21, 0.25)
        for i in range(7):
            h = (4, 6, 5)[i % 3]
            x = (i - 3) * 3.4
            box(
                f"building{i}", (x, 6, h / 2), (3.3, 3, h), (0.36, 0.42 + i * 0.03, 0.5)
            )
            box(f"window{i}", (x, 4.47, 1.65), (2.6, 0.05, 1.8), dark)
            box(f"stripe{i}", (x, -1.4, 0.006), (1.7, 0.12, 0.01), (0.92, 0.82, 0.47))
    elif layout == "room":
        floor = (0.49, 0.35, 0.26)
        box("wall", (0, 3.1, 1.8), (12, 0.2, 3.6), (0.76, 0.71, 0.6))
        box("door", (-2, 2.95, 1.1), (1.1, 0.08, 2.2), dark)
        box("table", (1.8, 1.5, 0.8), (2, 0.9, 0.1), (0.52, 0.3, 0.15))
        for i in range(4):
            box(
                f"leg{i}",
                (1 + 1.6 * (i % 2), 1.2 + 0.6 * (i // 2), 0.375),
                (0.1, 0.1, 0.75),
                dark,
            )
    props.update(spec.props)
    return {
        "layout": layout,
        "floor": floor,
        "height": height,
        "props": {key: value.model_dump(mode="json") for key, value in props.items()},
    }
