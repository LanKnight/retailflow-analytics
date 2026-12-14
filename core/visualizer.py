"""可视化叠加：功能区、门禁线、追踪框、轨迹、热力图与状态栏。"""

from __future__ import annotations

import cv2
import numpy as np

from .analytics import FrameMetrics, FootfallAnalyzer
from .config import AppConfig
from .detector import PersonTrack


def draw_zones(frame: np.ndarray, config: AppConfig, alpha: float = 0.16) -> np.ndarray:
    overlay = frame.copy()
    for zone in config.zones:
        poly = np.array(config.pixel_zone(zone, frame.shape[1], frame.shape[0]), np.int32)
        cv2.fillPoly(overlay, [poly], zone.color)
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    for zone in config.zones:
        poly = np.array(config.pixel_zone(zone, frame.shape[1], frame.shape[0]), np.int32)
        cv2.polylines(frame, [poly], True, zone.color, 2, cv2.LINE_AA)
        x, y = poly[0]
        labels = {
            "收银排队区": "CHECKOUT QUEUE",
            "促销堆头区": "PROMO ZONE",
            "入口缓冲区": "ENTRY BUFFER",
        }
        cv2.putText(frame, labels.get(zone.name, "ZONE"),
                    (int(x) + 6, int(y) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    zone.color, 2, cv2.LINE_AA)
    return frame


def draw_gate(frame: np.ndarray, config: AppConfig) -> np.ndarray:
    (x1, y1), (x2, y2) = config.pixel_gate(frame.shape[1], frame.shape[0])
    for offset in (-4, 4):
        cv2.line(frame, (int(x1 + offset), int(y1)), (int(x2 + offset), int(y2)),
                 (0, 255, 255), 2, cv2.LINE_AA)
    cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3, cv2.LINE_AA)
    mx, my = int((x1 + x2) / 2), int((y1 + y2) / 2)
    cv2.putText(frame, "GATE  IN / OUT", (mx - 90, my - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


def draw_tracks(
    frame: np.ndarray,
    tracks: list[PersonTrack],
    analyzer: FootfallAnalyzer,
    show_trail: bool = True,
) -> np.ndarray:
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        tid = track.track_id
        color = (40, 200, 90) if tid >= 0 else (0, 120, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"ID {tid}", (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
        cv2.circle(frame, (int(track.foot[0]), int(track.foot[1])), 3, (0, 0, 255), -1)

        if show_trail and tid >= 0 and tid in analyzer.states:
            trail = analyzer.states[tid].trail
            for i in range(1, len(trail)):
                p0, p1 = trail[i - 1], trail[i]
                cv2.line(frame, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])),
                         (255, 180, 0), 1, cv2.LINE_AA)
    return frame


def overlay_heatmap(frame: np.ndarray, heat_color: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    mask = (heat_color.sum(axis=2) > 25).astype(np.float32)[..., None]
    blend = frame.astype(np.float32) * (1 - alpha * mask) + heat_color.astype(np.float32) * (alpha * mask)
    return np.clip(blend, 0, 255).astype(np.uint8)


def draw_hud(frame: np.ndarray, metric: FrameMetrics, totals: dict[str, int]) -> np.ndarray:
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (330, 126), (12, 18, 30), -1)
    frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
    lines = [
        f"T {metric.timestamp:6.1f}s  FPS {metric.instant_fps:4.1f}  DET {metric.detections:2d}",
        f"IN {totals['in']:3d}   OUT {totals['out']:3d}   PRESENT {metric.occupancy:3d}",
        f"QUEUE {metric.queue_count:2d}   {'ALERT' if metric.queue_alert else 'NORMAL'}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (18, 34 + i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.66, (235, 245, 255), 2, cv2.LINE_AA)
    return frame
