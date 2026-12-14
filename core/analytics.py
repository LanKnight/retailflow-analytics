"""客流分析算法：越线计数、区域停留、热力图累积与排队告警。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

from .config import AppConfig, Point
from .detector import PersonTrack


@dataclass
class Alert:
    timestamp: float
    frame: int
    level: str
    kind: str
    message: str
    value: int


@dataclass
class FrameMetrics:
    frame: int
    timestamp: float
    detections: int
    entered: int = 0
    exited: int = 0
    occupancy: int = 0
    queue_count: int = 0
    queue_alert: bool = False
    instant_fps: float = 0.0


@dataclass
class TrackState:
    prev_foot: Point
    side: int
    last_seen: int
    last_cross: int = -10**9
    zone_entry: dict[str, int] = field(default_factory=dict)
    zone_dwell: dict[str, float] = field(default_factory=dict)
    zone_visits: dict[str, int] = field(default_factory=dict)
    trail: list[Point] = field(default_factory=list)


def _side(point: Point, p1: Point, p2: Point) -> float:
    """点到有向直线的叉积，符号表示所在侧。"""
    return (p2[0] - p1[0]) * (point[1] - p1[1]) - (p2[1] - p1[1]) * (point[0] - p1[0])


def _sign(value: float, eps: float = 8.0) -> int:
    if value > eps:
        return 1
    if value < -eps:
        return -1
    return 0


class FootfallAnalyzer:
    """逐帧状态机，所有统计量均由轨迹点（脚底中心）驱动。"""

    def __init__(self, config: AppConfig, width: int, height: int):
        self.config = config
        self.width = width
        self.height = height
        self.gate_px = config.pixel_gate(width, height)
        self.zone_px = {z.name: np.array(config.pixel_zone(z, width, height), np.int32) for z in config.zones}
        self.queue_zones = [z.name for z in config.zones if z.kind == "queue"]
        self.inside_sign = _sign(_side(config.inside_reference, *config.gate))
        if self.inside_sign == 0:
            self.inside_sign = -1

        self.states: dict[int, TrackState] = {}
        self.heat = np.zeros((height, width), dtype=np.float32)
        self.alerts: list[Alert] = []
        self.metrics: list[FrameMetrics] = []
        self.second_stats: dict[int, dict[str, float]] = {}
        self.cross_events: list[dict] = []
        self._zone_dwell_records: dict[str, list[float]] = {}
        self._zone_visit_counts: dict[str, int] = {}
        self._queue_streak = 0
        self._last_queue_alert = -1e9
        self._total_entered = 0
        self._total_exited = 0

    @property
    def total_entered(self) -> int:
        return self._total_entered

    @property
    def total_exited(self) -> int:
        return self._total_exited

    def update(
        self,
        tracks: Iterable[PersonTrack],
        frame_idx: int,
        fps: float,
        instant_fps: float = 0.0,
    ) -> FrameMetrics:
        cfg = self.config
        timestamp = frame_idx / fps if fps > 0 else 0.0
        tracks = list(tracks)
        active_ids: set[int] = set()
        entered, exited = 0, 0

        for track in tracks:
            tid = track.track_id
            if tid < 0:
                continue
            active_ids.add(tid)
            fx, fy = track.foot
            foot = (float(fx), float(fy))
            side = _sign(_side(foot, *self.gate_px))
            state = self.states.get(tid)

            if state is None:
                state = TrackState(prev_foot=foot, side=side, last_seen=frame_idx)
                self.states[tid] = state

            step = float(np.hypot(foot[0] - state.prev_foot[0], foot[1] - state.prev_foot[1]))

            # 双向越线：要求连续两帧处于直线两侧，且位移合理、有冷却时间
            if (
                side != 0
                and state.side != 0
                and side != state.side
                and step <= cfg.max_crossing_step_px
                and frame_idx - state.last_cross > cfg.crossing_cooldown_sec * fps
            ):
                direction = "IN" if side == self.inside_sign else "OUT"
                if direction == "IN":
                    entered += 1
                    self._total_entered += 1
                else:
                    exited += 1
                    self._total_exited += 1
                state.last_cross = frame_idx
                self.cross_events.append(
                    {
                        "track_id": tid,
                        "frame": frame_idx,
                        "time_sec": round(timestamp, 2),
                        "direction": direction,
                        "foot_x": round(fx, 1),
                        "foot_y": round(fy, 1),
                    }
                )

            if side != 0:
                state.side = side

            # 区域进出与停留时间累积
            for zone_name, poly in self.zone_px.items():
                inside = cv2.pointPolygonTest(poly, foot, False) >= 0
                if inside and zone_name not in state.zone_entry:
                    state.zone_entry[zone_name] = frame_idx
                elif not inside and zone_name in state.zone_entry:
                    dwell = (frame_idx - state.zone_entry.pop(zone_name)) / fps
                    state.zone_dwell[zone_name] = state.zone_dwell.get(zone_name, 0.0) + dwell
                    state.zone_visits[zone_name] = state.zone_visits.get(zone_name, 0) + 1
                    self._zone_dwell_records.setdefault(zone_name, []).append(dwell)
                    self._zone_visit_counts[zone_name] = self._zone_visit_counts.get(zone_name, 0) + 1

            # 轨迹尾迹与热力累积
            state.trail.append(foot)
            if len(state.trail) > cfg.trail_length:
                state.trail.pop(0)
            hx = int(np.clip(fx, 0, self.width - 1))
            hy = int(np.clip(fy, 0, self.height - 1))
            self.heat[hy, hx] += 1.0
            state.prev_foot = foot
            state.last_seen = frame_idx

        # 清理长时间消失的轨迹（保留其累计停留统计的副本）
        stale = [tid for tid, s in self.states.items() if frame_idx - s.last_seen > int(3 * fps)]
        for tid in stale:
            self.states.pop(tid, None)

        # 排队区人数与持续超限告警
        queue_count = 0
        for name in self.queue_zones:
            poly = self.zone_px[name]
            for track in tracks:
                if track.track_id >= 0 and cv2.pointPolygonTest(poly, track.foot, False) >= 0:
                    queue_count += 1
        queue_alert = False
        if queue_count >= cfg.queue_threshold:
            self._queue_streak += 1
        else:
            self._queue_streak = 0
        if (
            self._queue_streak >= cfg.queue_persist_frames
            and timestamp - self._last_queue_alert > cfg.alert_cooldown_sec
        ):
            self._last_queue_alert = timestamp
            queue_alert = True
            self.alerts.append(
                Alert(
                    timestamp=round(timestamp, 2),
                    frame=frame_idx,
                    level="WARN",
                    kind="QUEUE_OVERFLOW",
                    message=f"收银排队区人数 {queue_count} 达到告警阈值 {cfg.queue_threshold}",
                    value=queue_count,
                )
            )

        # 在场人数：近期出现且位于门禁线内侧
        occupancy = sum(
            1
            for s in self.states.values()
            if frame_idx - s.last_seen <= int(1.5 * fps) and s.side == self.inside_sign
        )

        metric = FrameMetrics(
            frame=frame_idx,
            timestamp=round(timestamp, 2),
            detections=len(tracks),
            entered=entered,
            exited=exited,
            occupancy=occupancy,
            queue_count=queue_count,
            queue_alert=queue_alert,
            instant_fps=round(instant_fps, 1),
        )
        self.metrics.append(metric)

        sec = int(timestamp)
        slot = self.second_stats.setdefault(sec, {"in": 0, "out": 0, "occupancy": 0, "queue": 0})
        slot["in"] += entered
        slot["out"] += exited
        slot["occupancy"] = max(slot["occupancy"], occupancy)
        slot["queue"] = max(slot["queue"], queue_count)
        return metric

    def finalize(self, fps: float) -> None:
        """视频结束时结算仍在区域内的停留时间。"""
        last_frame = self.metrics[-1].frame if self.metrics else 0
        for state in self.states.values():
            for zone_name, start in list(state.zone_entry.items()):
                dwell = (last_frame - start) / fps
                state.zone_dwell[zone_name] = state.zone_dwell.get(zone_name, 0.0) + dwell
                state.zone_visits[zone_name] = state.zone_visits.get(zone_name, 0) + 1
                self._zone_dwell_records.setdefault(zone_name, []).append(dwell)
                self._zone_visit_counts[zone_name] = self._zone_visit_counts.get(zone_name, 0) + 1
                state.zone_entry.pop(zone_name, None)

    def heatmap_image(self, sigma: float | None = None) -> np.ndarray:
        """返回 BGR 热力图叠加底图。"""
        sigma = self.config.heatmap_sigma if sigma is None else sigma
        blurred = cv2.GaussianBlur(self.heat, (0, 0), sigmaX=sigma, sigmaY=sigma)
        if blurred.max() > 0:
            normalized = np.clip(blurred / blurred.max(), 0, 1)
        else:
            normalized = np.zeros_like(blurred)
        color = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        return color

    def zone_summary(self) -> pd.DataFrame:
        rows = []
        for zone in self.config.zones:
            dwells = self._zone_dwell_records.get(zone.name, [])
            rows.append(
                {
                    "区域": zone.name,
                    "访问次数": self._zone_visit_counts.get(zone.name, 0),
                    "累计停留(s)": round(sum(dwells), 1),
                    "平均停留(s)": round(float(np.mean(dwells)), 1) if dwells else 0.0,
                    "类型": "排队区" if zone.kind == "queue" else "功能区",
                }
            )
        return pd.DataFrame(rows)

    def timeline(self) -> pd.DataFrame:
        rows = [
            {
                "时间(s)": sec,
                "进店": int(v["in"]),
                "离店": int(v["out"]),
                "在场": int(v["occupancy"]),
                "排队人数": int(v["queue"]),
            }
            for sec, v in sorted(self.second_stats.items())
        ]
        return pd.DataFrame(rows)

    def alert_log(self) -> pd.DataFrame:
        if not self.alerts:
            return pd.DataFrame(columns=["时间(s)", "级别", "事件", "说明", "数值"])
        return pd.DataFrame(
            [
                {
                    "时间(s)": a.timestamp,
                    "级别": a.level,
                    "事件": a.kind,
                    "说明": a.message,
                    "数值": a.value,
                }
                for a in self.alerts
            ]
        )

    def crossing_log(self) -> pd.DataFrame:
        return pd.DataFrame(self.cross_events)

    def summary(self, fps: float, processed_frames: int, elapsed: float) -> dict:
        avg_dwell = self.zone_summary()["平均停留(s)"].mean()
        return {
            "进店人数": self.total_entered,
            "离店人数": self.total_exited,
            "净流入": self.total_entered - self.total_exited,
            "越线事件": len(self.cross_events),
            "排队告警": len(self.alerts),
            "平均区域停留(s)": round(float(avg_dwell), 1) if processed_frames else 0.0,
            "处理帧数": processed_frames,
            "视频时长(s)": round(processed_frames / fps, 1),
            "处理耗时(s)": round(elapsed, 2),
            "平均处理帧率(FPS)": round(processed_frames / elapsed, 1) if elapsed > 0 else 0.0,
        }
