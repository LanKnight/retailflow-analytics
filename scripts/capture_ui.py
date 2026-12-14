"""用无头浏览器截取 Streamlit 仪表盘各标签页，作为实验报告配图。"""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ASSETS = Path(__file__).resolve().parents[1] / "report_assets"
URL = "http://127.0.0.1:8501"


def shot(page, name: str) -> None:
    page.screenshot(path=str(ASSETS / name), full_page=True)
    print(f"saved {name}")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1680, "height": 1900}, device_scale_factor=1)
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_selector("text=进店人数", timeout=420000)
        # 等首帧图像真正渲染出来再截图
        page.wait_for_function(
            "() => Array.from(document.querySelectorAll('img')).some("
            "i => i.complete && i.naturalWidth > 600)",
            timeout=180000,
        )
        time.sleep(3)

        shot(page, "ui_overview.png")
        for label, filename in [
            ("区域热力", "ui_heatmap.png"),
            ("统计趋势", "ui_trends.png"),
            ("告警日志", "ui_alerts.png"),
            ("算法说明", "ui_algorithm.png"),
        ]:
            try:
                page.locator('[role="tab"]').filter(has_text=label).first.click(timeout=10000)
                time.sleep(2)
                shot(page, filename)
            except Exception as exc:
                print(f"skip {filename}: {exc}")

        browser.close()


if __name__ == "__main__":
    main()
