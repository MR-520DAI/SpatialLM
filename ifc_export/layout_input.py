"""Read the SpatialLM layout text used by the IFC reconstruction."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

@dataclass
class WallData:
    name: str
    x1: float; y1: float; z1: float
    x2: float; y2: float; z2: float
    height: float
    thickness: float

@dataclass
class DoorData:
    name: str
    parent_wall: str
    cx: float; cy: float; cz: float
    width: float
    height: float

@dataclass
class WindowData:
    name: str
    parent_wall: str
    cx: float; cy: float; cz: float
    width: float
    height: float

@dataclass
class BboxData:
    name: str
    obj_class: str
    cx: float; cy: float; cz: float
    rotation: float
    length: float; width: float; height: float


def parse_spatiallm_txt(filepath: Path):
    walls, doors, windows, bboxes = [], [], [], []

    with filepath.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Wall
            m = re.match(
                r"(wall_\w+)=Wall\(([^)]+)\)", line)
            if m:
                name = m.group(1)
                vals = [float(v) for v in m.group(2).split(",")]
                walls.append(WallData(name, *vals))
                continue

            # Door
            m = re.match(
                r"(door_\w+)=Door\((\w+),([^)]+)\)", line)
            if m:
                name = m.group(1)
                parent = m.group(2)
                vals = [float(v) for v in m.group(3).split(",")]
                doors.append(DoorData(name, parent, *vals))
                continue

            # Window
            m = re.match(
                r"(window_\w+)=Window\((\w+),([^)]+)\)", line)
            if m:
                name = m.group(1)
                parent = m.group(2)
                vals = [float(v) for v in m.group(3).split(",")]
                windows.append(WindowData(name, parent, *vals))
                continue

            # Bbox
            m = re.match(
                r"(bbox_\w+)=Bbox\((\w+),([^)]+)\)", line)
            if m:
                name = m.group(1)
                cls = m.group(2)
                vals = [float(v) for v in m.group(3).split(",")]
                bboxes.append(BboxData(name, cls, *vals))
                continue

    print(f"Parsed {len(walls)} walls, {len(doors)} doors, "
          f"{len(windows)} windows, {len(bboxes)} objects")
    return walls, doors, windows, bboxes


def wall_length(w: WallData) -> float:
    return math.sqrt((w.x2 - w.x1)**2 + (w.y2 - w.y1)**2)
