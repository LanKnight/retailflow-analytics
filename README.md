# RetailFlow Analytics — 零售客流热力分析系统

基于 **Ultralytics YOLO** 目标检测开源项目的功能扩展：在 YOLO 行人检测之上接入 ByteTrack 多目标追踪，实现零售场景下的**双向进出计数、区域热力图与停留时长分析、排队超限告警**，并通过 Streamlit 仪表盘进行可视化交互。

> 原开源项目：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）
> 本仓库地址：https://github.com/LanKnight/retailflow-analytics

## 核心功能

| 功能 | 实现方式 |
| --- | --- |
| 行人检测 | YOLOv8n COCO 预训练权重，仅保留 `person` 类 |
| 多目标追踪 | ByteTrack，稳定 ID，避免同一顾客被重复计数 |
| 双向门禁计数 | 脚底中心点相对门禁直线的有向叉积 + 冷却时间防抖 |
| 区域停留分析 | 多边形射线法判定进出，按 ID 统计访问次数与停留时长 |
| 人流热力图 | 脚底坐标累积 → 高斯平滑 → JET 伪彩叠加 |
| 排队告警 | 排队区人数连续超限触发，带告警冷却 |
| 仪表盘 | Streamlit：实时画面、热力图、趋势图、告警日志、数据导出 |

## 环境安装

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# GPU 用户建议安装 CUDA 版 PyTorch（以 CUDA 12.6 为例）：
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 torchvision==0.29.1
```

## 运行

```bash
# 仪表盘
streamlit run app.py

# 批量分析并导出截图/CSV
python scripts/run_offline.py --seconds 0

# 消融实验
python scripts/benchmark.py
```

演示视频默认使用 `data/supermarket.mp4`。若仓库未包含视频文件，可自行下载：

```bash
curl -L -o data/supermarket.mp4 \
  https://raw.githubusercontent.com/MohamedAziz-Khezami/storevision/main/supermarket.mp4
```

视频来源：[StoreVision 公开演示素材](https://github.com/MohamedAziz-Khezami/storevision)，仅用于课程实验演示。

## 目录结构

```text
retail_flow/
├── app.py                     # Streamlit 仪表盘
├── core/
│   ├── config.py              # 门禁线、功能区、模型与阈值配置
│   ├── detector.py            # YOLO + ByteTrack 封装（含质心匹配消融）
│   ├── analytics.py           # 越线计数、停留统计、热力图、告警
│   ├── visualizer.py          # 画面叠加绘制
│   └── pipeline.py            # 视频分析流水线与导出
├── scripts/
│   ├── run_offline.py         # 批量分析与截图导出
│   └── benchmark.py           # 消融实验
├── data/                      # 演示视频
├── outputs/                   # CSV、标注视频、实验数据
└── report_assets/             # 实验报告截图
```

## 方法与结果摘要

- 检测阶段只保留 person 类，减少货架、购物车等无关目标的干扰。
- 追踪阶段 ByteTrack 为每位顾客分配稳定 ID；消融实验表明质心匹配在遮挡场景下会产生更多 ID 切换，导致进出计数偏差增大。
- 计数判据采用**有向叉积符号翻转**，并要求相邻帧位移小于阈值、同一 ID 有冷却时间，有效抑制边界抖动造成的重复计数。
- 热力图反映顾客脚底落点的长期分布，可直接用于货架布局与促销位评估。

详细算法原理、实验设置与结果分析见同目录下的 Word 实验报告。
