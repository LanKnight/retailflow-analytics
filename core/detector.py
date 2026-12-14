"""YOLO 行人检测与 ByteTrack 多目标追踪封装。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import AppConfig, Point, resolve_device


@dataclass
class PersonTrack:
    track_id: int
    bbox: tuple[float, float, float, float]
    foot: Point
    conf: float
    source: str = "bytetrack"  # bytetrack / centroid-fallback


class PersonDetector:
    """只保留 COCO person 类；追踪开启时用 ByteTrack，关闭时用简易质心匹配做消融对照。"""

    def __init__(self, config: AppConfig):
        from ultralytics import YOLO

        self.config = config
        self.device = resolve_device(config.device)
        self.model = YOLO(config.model_name)
        self._fallback_next_id = 1
        self._fallback_tracks: dict[int, Point] = {}

    @property
    def model_info(self) -> dict[str, Any]:
        params = sum(p.numel() for p in self.model.model.parameters())
        return {
            "model": self.config.model_name,
            "device": self.device,
            "parameters": params,
            "classes": len(self.model.names),
        }

    def detect(self, frame: np.ndarray, use_tracking: bool | None = None) -> list[PersonTrack]:
        cfg = self.config
        use_tracking = cfg.use_tracking if use_tracking is None else use_tracking

        kwargs: dict[str, Any] = dict(
            source=frame,
            classes=[0],
            conf=cfg.conf,
            iou=cfg.iou,
            device=self.device,
            verbose=False,
        )
        if use_tracking:
            results = self.model.track(
                **kwargs, persist=True, tracker=cfg.tracker
            )
        else:
            results = self.model(**kwargs)

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            if not use_tracking:
                self._fallback_tracks.clear()
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy() if boxes.id is not None else None

        tracks: list[PersonTrack] = []
        for i, (box, conf) in enumerate(zip(xyxy, confs)):
            x1, y1, x2, y2 = (float(v) for v in box)
            foot = ((x1 + x2) / 2.0, y2)
            if use_tracking and ids is not None:
                tid = int(ids[i])
            else:
                tid = -1
            tracks.append(
                PersonTrack(
                    track_id=tid,
                    bbox=(x1, y1, x2, y2),
                    foot=foot,
                    conf=float(conf),
                    source="bytetrack" if use_tracking else "centroid-fallback",
                )
            )

        if not use_tracking:
            tracks = self._assign_fallback_ids(tracks)
        return tracks

    def _assign_fallback_ids(self, tracks: list[PersonTrack]) -> list[PersonTrack]:
        """无 ByteTrack 时用 Euclidean 距离做最近邻关联，用于消融实验。"""
        updated: list[PersonTrack] = []
        used: set[int] = set()
        max_dist = 60.0

        for track in tracks:
            best_id, best_dist = None, max_dist
            for tid, point in self._fallback_tracks.items():
                if tid in used:
                    continue
                d = float(np.hypot(track.foot[0] - point[0], track.foot[1] - point[1]))
                if d < best_dist:
                    best_id, best_dist = tid, d
            if best_id is None:
                best_id = self._fallback_next_id
                self._fallback_next_id += 1
            used.add(best_id)
            updated.append(
                PersonTrack(
                    track_id=best_id,
                    bbox=track.bbox,
                    foot=track.foot,
                    conf=track.conf,
                    source="centroid-fallback",
                )
            )

        self._fallback_tracks = {t.track_id: t.foot for t in updated}
        return updated
