"""视频分析流水线：检测 → 追踪 → 统计 → 可视化 → 导出。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .analytics import FootfallAnalyzer, FrameMetrics
from .config import AppConfig
from .detector import PersonDetector, PersonTrack
from .visualizer import draw_gate, draw_hud, draw_tracks, draw_zones, overlay_heatmap


@dataclass
class ProcessedFrame:
    index: int
    timestamp: float
    annotated: np.ndarray
    heat_overlay: np.ndarray
    metric: FrameMetrics
    tracks: list[PersonTrack] = field(default_factory=list)


@dataclass
class AnalysisBundle:
    frames: list[ProcessedFrame]
    frame_jpegs: list[bytes]
    timeline: pd.DataFrame
    zones: pd.DataFrame
    alerts: pd.DataFrame
    crossings: pd.DataFrame
    summary: dict
    fps: float
    width: int
    height: int
    model_info: dict


class VideoPipeline:
    def __init__(self, config: AppConfig):
        self.config = config

    def iter_frames(self, max_frames: int | None = None) -> tuple[FootfallAnalyzer, Callable]:
        """返回 (分析器, 帧生成器)，生成器逐帧产出可视化结果。"""
        cap = cv2.VideoCapture(str(self.config.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开视频: {self.config.video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        detector = PersonDetector(self.config)
        analyzer = FootfallAnalyzer(self.config, width, height)
        analyzer.detector_info = detector.model_info

        def generator():
            frame_idx = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if max_frames and frame_idx >= max_frames:
                        break
                    started = time.perf_counter()
                    tracks = detector.detect(frame)
                    elapsed = time.perf_counter() - started
                    metric = analyzer.update(tracks, frame_idx, fps, 1.0 / max(elapsed, 1e-6))

                    base = frame.copy()
                    base = draw_zones(base, self.config)
                    base = draw_gate(base, self.config)
                    base = draw_tracks(base, tracks, analyzer)
                    heat_color = analyzer.heatmap_image()
                    heat_overlay = overlay_heatmap(base.copy(), heat_color)
                    base = draw_hud(base, metric, {"in": analyzer.total_entered, "out": analyzer.total_exited})

                    yield ProcessedFrame(
                        index=frame_idx,
                        timestamp=metric.timestamp,
                        annotated=base,
                        heat_overlay=heat_overlay,
                        metric=metric,
                        tracks=tracks,
                    )
                    frame_idx += 1
            finally:
                cap.release()
                analyzer.finalize(fps)

        return analyzer, generator()

    def run(
        self,
        progress_callback: Callable[[int, int], None] | None = None,
        export: bool = True,
    ) -> AnalysisBundle:
        analyzer, frames_gen = self.iter_frames(self.config.max_frames or None)
        detector_info = getattr(analyzer, "detector_info", {})
        started = time.perf_counter()
        frames: list[ProcessedFrame] = []
        jpegs: list[bytes] = []
        probe = cv2.VideoCapture(str(self.config.video_path))
        total = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        probe.release()

        for processed in frames_gen:
            frames.append(processed)
            ok, buf = cv2.imencode(".jpg", processed.annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                jpegs.append(buf.tobytes())
            if progress_callback and processed.index % 30 == 0:
                progress_callback(processed.index, total)

        elapsed = time.perf_counter() - started
        fps = (
            1.0 / max(frames[1].timestamp - frames[0].timestamp, 1e-6)
            if len(frames) > 1
            else 25.0
        )

        bundle = AnalysisBundle(
            frames=frames,
            frame_jpegs=jpegs,
            timeline=analyzer.timeline(),
            zones=analyzer.zone_summary(),
            alerts=analyzer.alert_log(),
            crossings=analyzer.crossing_log(),
            summary=analyzer.summary(fps, len(frames), elapsed),
            fps=float(fps),
            width=frames[0].annotated.shape[1],
            height=frames[0].annotated.shape[0],
            model_info=detector_info,
        )
        if export:
            self._export(bundle, analyzer)
        return bundle

    def _export(self, bundle: AnalysisBundle, analyzer: FootfallAnalyzer) -> None:
        out = self.config.OUTPUT_DIR
        out.mkdir(parents=True, exist_ok=True)
        bundle.timeline.to_csv(out / "timeline.csv", index=False, encoding="utf-8-sig")
        bundle.zones.to_csv(out / "zone_summary.csv", index=False, encoding="utf-8-sig")
        bundle.alerts.to_csv(out / "alerts.csv", index=False, encoding="utf-8-sig")
        bundle.crossings.to_csv(out / "crossing_events.csv", index=False, encoding="utf-8-sig")
        (out / "summary.json").write_text(
            json.dumps({**bundle.summary, **bundle.model_info}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 导出带标注的演示视频
        writer = cv2.VideoWriter(
            str(out / "annotated_demo.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(bundle.fps, 1.0),
            (bundle.width, bundle.height),
        )
        if writer.isOpened():
            for processed in bundle.frames:
                writer.write(processed.annotated)
            writer.release()

        # 导出热力图峰值帧与正常帧
        if bundle.frames:
            peak = max(bundle.frames, key=lambda f: f.metric.queue_count)
            gray = cv2.cvtColor(peak.annotated, cv2.COLOR_BGR2GRAY)
            base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            heat_panel = overlay_heatmap(base, analyzer.heatmap_image(), 0.88)
            assets = self.config.ASSETS_DIR
            assets.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(assets / "heatmap_peak.png"), heat_panel)
            cv2.imwrite(str(assets / "annotated_peak.png"), peak.annotated)
            comparison = np.hstack([peak.annotated, heat_panel])
            cv2.imwrite(str(assets / "detection_vs_heatmap.png"), comparison)
