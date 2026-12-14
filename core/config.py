"""全局配置：视频路径、模型参数、门禁线与功能区几何定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR.parent / "data"
ASSETS_DIR = BASE_DIR / "report_assets"
OUTPUT_DIR = BASE_DIR / "outputs"

Point = tuple[float, float]


@dataclass(frozen=True)
class Zone:
    """归一化坐标定义的功能区。"""

    name: str
    polygon: tuple[Point, ...]
    color: tuple[int, int, int]
    kind: str = "area"  # area / queue


@dataclass
class AppConfig:
    OUTPUT_DIR: Path = OUTPUT_DIR
    ASSETS_DIR: Path = ASSETS_DIR
    video_path: Path = DATA_DIR / "supermarket.mp4"
    model_name: str = "yolov8n.pt"
    conf: float = 0.45
    iou: float = 0.50
    device: str = "auto"
    use_tracking: bool = True
    tracker: str = "bytetrack.yaml"

    # 右下角入口的斜向门禁线：线内侧为商场内部
    gate: tuple[Point, Point] = ((0.755, 1.00), (1.00, 0.705))
    inside_reference: Point = (0.50, 0.50)

    zones: tuple[Zone, ...] = (
        Zone(
            name="收银排队区",
            polygon=(
                (0.105, 0.075),
                (0.585, 0.075),
                (0.585, 0.430),
                (0.105, 0.430),
            ),
            color=(0, 0, 255),
            kind="queue",
        ),
        Zone(
            name="促销堆头区",
            polygon=(
                (0.330, 0.470),
                (0.585, 0.470),
                (0.585, 0.875),
                (0.330, 0.875),
            ),
            color=(0, 200, 255),
            kind="area",
        ),
        Zone(
            name="入口缓冲区",
            polygon=(
                (0.745, 0.735),
                (1.000, 0.700),
                (1.000, 1.000),
                (0.745, 1.000),
            ),
            color=(60, 220, 120),
            kind="area",
        ),
    )

    queue_threshold: int = 4
    queue_persist_frames: int = 4
    alert_cooldown_sec: float = 8.0
    crossing_cooldown_sec: float = 2.0
    max_crossing_step_px: float = 160.0
    heatmap_sigma: float = 26.0
    trail_length: int = 24
    max_frames: int = 0  # 0 表示处理全部帧

    def pixel_gate(self, width: int, height: int) -> tuple[Point, Point]:
        return (
            (self.gate[0][0] * width, self.gate[0][1] * height),
            (self.gate[1][0] * width, self.gate[1][1] * height),
        )

    def pixel_zone(self, zone: Zone, width: int, height: int) -> list[Point]:
        return [(x * width, y * height) for x, y in zone.polygon]


def resolve_device(name: str) -> str:
    """自动选择可用 GPU，否则回退 CPU。"""
    if name != "auto":
        return name
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
