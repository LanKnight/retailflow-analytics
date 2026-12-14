"""消融实验：比较 ByteTrack 与简易质心匹配在不同置信度下的表现。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import AppConfig, VideoPipeline  # noqa: E402



def main() -> None:
    probe = cv2.VideoCapture(str(AppConfig().video_path))
    fps = probe.get(cv2.CAP_PROP_FPS) or 25.0
    probe.release()
    frames = int(40 * fps)

    rows = []
    for tracking in (True, False):
        for conf in (0.35, 0.45, 0.55):
            cfg = AppConfig(conf=conf, use_tracking=tracking, max_frames=frames)
            bundle = VideoPipeline(cfg).run(export=False)
            row = {
                "追踪方式": "ByteTrack" if tracking else "质心匹配(消融)",
                "置信度": conf,
                **bundle.summary,
            }
            rows.append(row)
            print(f"{row['追踪方式']} conf={conf}: IN={row['进店人数']} OUT={row['离店人数']} "
                  f"FPS={row['平均处理帧率(FPS)']}")

    df = pd.DataFrame(rows)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "benchmark.csv", index=False, encoding="utf-8-sig")
    (out / "benchmark.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"消融结果已保存至 {out / 'benchmark.csv'}")


if __name__ == "__main__":
    main()
