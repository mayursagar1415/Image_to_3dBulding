"""Strict CAD Intermediate Representation (IR) and Patch schemas."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal


STANDARD_LAYERS: dict[str, int] = {
    "A-WALL": 7,    # White/Black
    "A-DOOR": 3,    # Green
    "A-WINDOW": 4,  # Cyan
    "A-DIM": 1,     # Red
    "A-TEXT": 2,    # Yellow
    "A-GEOM": 5,    # Blue
}

EntityType = Literal["line", "polyline", "circle", "arc", "text"]
PatchOp = Literal[
    "add_line",
    "add_circle",
    "add_text",
    "delete_in_box",
    "move_layer",
    "scale_all",
    "translate_all",
    "snap_gaps",
    "rename_layer",
]


@dataclass
class CadEntity:
    """Single geometric or annotation entity in CAD IR."""

    type: EntityType
    layer: str = "A-GEOM"
    # line: x1, y1, x2, y2
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    # polyline: list of [x, y]
    points: list[list[float]] | None = None
    closed: bool = False
    # circle / arc: cx, cy, r, start_angle, end_angle
    cx: float | None = None
    cy: float | None = None
    r: float | None = None
    start_angle: float | None = None
    end_angle: float | None = None
    # text: text, x, y, height
    text: str | None = None
    x: float | None = None
    y: float | None = None
    height: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CadEntity":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class CadDocument:
    """Normalized CAD document containing units, bounds, and entities."""

    units: str = "mm"
    width: float = 1000.0
    height: float = 1000.0
    source_type: str = "unknown"
    entities: list[CadEntity] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "units": self.units,
            "width": self.width,
            "height": self.height,
            "source_type": self.source_type,
            "entities": [e.to_dict() for e in self.entities],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CadDocument":
        entities = [CadEntity.from_dict(e) for e in data.get("entities", [])]
        return cls(
            units=data.get("units", "mm"),
            width=float(data.get("width", 1000.0)),
            height=float(data.get("height", 1000.0)),
            source_type=data.get("source_type", "unknown"),
            entities=entities,
        )


@dataclass
class CadPatch:
    """Structured CAD/DXF edit operation produced by the Student Model or parser."""

    op: PatchOp
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
