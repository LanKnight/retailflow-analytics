"""批量分析演示视频，导出报告所需截图与数据文件。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import AppConfig, VideoPipeline  # noqa: E402

ASSETS = ROOT / "report_assets"


def main() -> None:
    parser = argparse.ArgumentParser(description="RetailFlow 离线分析")
    parser.add_argument("--seconds", type=int, default=0, help="分析前 N 秒，0 表示全部")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--tracking", action="store_true", default=True)
    parser.add_argument("--no-tracking", dest="tracking", action="store_false")
    args = parser.parse_args()

    cfg = AppConfig(conf=args.conf, use_tracking=args.tracking)
    probe = cv2.VideoCapture(str(cfg.video_path))
    fps = probe.get(cv2.CAP_PROP_FPS) or 25.0
    probe.release()
    cfg.max_frames = int(args.seconds * fps) if args.seconds else 0

    ASSETS.mkdir(parents=True, exist_ok=True)
    bundle = VideoPipeline(cfg).run()
    print(json.dumps(bundle.summary, ensure_ascii=False, indent=2))

    # 多时刻截图：原始帧、标注帧、热力帧
    sample_times = [0, 15, 30, 45, 60, 75, 90]
    for sec in sample_times:
        idx = min(int(sec * bundle.fps), len(bundle.frames) - 1)
        if idx < 0:
            continue
        frame = bundle.frames[idx]
        cv2.imwrite(str(ASSETS / f"frame_{sec:03d}s_annotated.png"), frame.annotated)
        cv2.imwrite(str(ASSETS / f"frame_{sec:03d}s_heat.png"), frame.heat_overlay)
        cap = cv2.VideoCapture(str(cfg.video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, original = cap.read()
        if ok:
            cv2.imwrite(str(ASSETS / f"frame_{sec:03d}s_original.png"), original)
        cap.release()

    # 首帧对照图：原始 / 检测 / 热力
    first = bundle.frames[0]
    cap = cv2.VideoCapture(str(cfg.video_path))
    ok, original = cap.read()
    cap.release()
    if ok:
        resized = cv2.resize(original, (first.annotated.shape[1], first.annotated.shape[0]))
        trio = cv2.hconcat([resized, first.annotated, first.heat_overlay])
        cv2.imwrite(str(ASSETS / "pipeline_comparison.png"), trio)

    print(f"截图已保存至 {ASSETS}")


if __name__ == "__main__":
    main()
