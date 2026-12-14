"""RetailFlow Analytics —— 基于 YOLO 与 ByteTrack 的零售客流热力分析仪表盘。"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from core import AnalysisBundle, AppConfig, VideoPipeline

st.set_page_config(
    page_title="RetailFlow Analytics | 零售客流智能分析",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
  .stApp { background: linear-gradient(160deg,#070d18 0%,#0f1b2d 45%,#08111e 100%); }
  section[data-testid="stSidebar"] { background: rgba(9,17,30,.92); border-right:1px solid #1d3557; }
  .brand {font-size:26px;font-weight:800;letter-spacing:.5px;
          background:linear-gradient(90deg,#43e8d8,#5b9dff,#b47cff);
          -webkit-background-clip:text;color:transparent;}
  .brand-sub {color:#8ea9c9;font-size:13px;margin-top:-6px;margin-bottom:18px;}
  .kpi {background:linear-gradient(145deg,rgba(24,42,66,.92),rgba(12,22,38,.92));
        border:1px solid var(--accent);border-radius:14px;padding:14px 16px;
        box-shadow:0 8px 26px rgba(0,0,0,.28);min-height:104px;}
  .kpi-label {color:#9fb6d1;font-size:12px;letter-spacing:1px;text-transform:uppercase;}
  .kpi-value {color:var(--accent);font-size:32px;font-weight:800;line-height:1.2;margin:6px 0 2px;}
  .kpi-sub {color:#6f89a8;font-size:11px;}
  .tag {display:inline-block;padding:3px 10px;border-radius:20px;font-size:11px;
        background:rgba(67,232,216,.12);color:#43e8d8;border:1px solid rgba(67,232,216,.35);margin-right:8px;}
  .tag.purple {background:rgba(180,124,255,.12);color:#b47cff;border-color:rgba(180,124,255,.35);}
  .tag.orange {background:rgba(255,176,72,.12);color:#ffb048;border-color:rgba(255,176,72,.35);}
  h1,h2,h3 {color:#e8f2ff !important;}
  .stTabs [data-baseweb="tab-list"] {gap:10px;}
  .stTabs [data-baseweb="tab"] {background:rgba(20,36,58,.7);border-radius:10px 10px 0 0;color:#9fb6d1;}
  .stTabs [aria-selected="true"] {background:rgba(67,232,216,.14) !important;color:#43e8d8 !important;}
  .stDataFrame {background:rgba(11,22,38,.8) !important;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
videos = sorted(p for p in DATA_DIR.glob("*.mp4"))
videos = sorted(videos, key=lambda p: (p.name != "supermarket.mp4", p.name))

with st.sidebar:
    st.markdown('<div class="brand">RetailFlow</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">零售客流智能分析平台 · YOLOv8 + ByteTrack</div>', unsafe_allow_html=True)
    st.divider()
    video_name = st.selectbox("演示视频", [p.name for p in videos], index=0)
    model_name = st.selectbox("检测模型", ["yolov8n.pt", "yolov8s.pt", "yolo11n.pt"], index=0)
    conf = st.slider("置信度阈值", 0.20, 0.80, 0.45, 0.05)
    iou = st.slider("NMS IoU 阈值", 0.30, 0.75, 0.50, 0.05)
    use_tracking = st.checkbox("启用 ByteTrack 追踪", value=True)
    queue_threshold = st.number_input("排队告警阈值（人）", 2, 15, 4, 1)
    seconds = st.selectbox("分析时长", [15, 30, 60, 0], index=3, format_func=lambda s: "全部视频" if s == 0 else f"前 {s} 秒")
    st.divider()
    if st.button("🚀 应用参数并重新分析", use_container_width=True, type="primary"):
        st.cache_resource.clear()
        st.rerun()
    st.caption("参数改变后需点击上方按钮重新计算。")
    st.divider()
    st.markdown("**数据导出**")


@st.cache_resource(show_spinner="正在运行 YOLO 检测与客流统计，请稍候…")
def analyze(video: str, model: str, conf: float, iou: float, tracking: bool, seconds: int, queue_threshold: int) -> AnalysisBundle:
    cfg = AppConfig(
        video_path=DATA_DIR / video,
        model_name=model,
        conf=conf,
        iou=iou,
        use_tracking=tracking,
        max_frames=0,
    )
    cfg.queue_threshold = queue_threshold
    pipeline = VideoPipeline(cfg)
    if seconds:
        probe = __import__("cv2").VideoCapture(str(cfg.video_path))
        src_fps = probe.get(__import__("cv2").CAP_PROP_FPS) or 25.0
        probe.release()
        cfg.max_frames = int(seconds * src_fps)
    return pipeline.run()


bundle: AnalysisBundle = analyze(video_name, model_name, conf, iou, use_tracking, seconds, queue_threshold)

with st.sidebar:
    st.download_button(
        "下载秒级统计 CSV",
        data=bundle.timeline.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        file_name="retailflow_timeline.csv",
        use_container_width=True,
    )
    st.download_button(
        "下载告警日志 CSV",
        data=bundle.alerts.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
        file_name="retailflow_alerts.csv",
        use_container_width=True,
    )
    st.caption(f"模型参数量：{bundle.model_info.get('parameters', 0) / 1e6:.1f} M · 设备：{bundle.model_info.get('device')}")

st.markdown('<div class="brand">零售客流热力分析平台</div>', unsafe_allow_html=True)
st.markdown(
    '<span class="tag">YOLOv8 Detection</span><span class="tag purple">ByteTrack</span>'
    '<span class="tag orange">Region Heatmap</span><span class="tag">Realtime Dashboard</span>',
    unsafe_allow_html=True,
)
st.caption("检测 → 多目标追踪 → 门禁线双向计数 → 区域停留与热力图 → 排队超限告警")

s = bundle.summary
cols = st.columns(6)


def kpi_card(column, label: str, value, sub: str, color: str) -> None:
    column.markdown(
        f'<div class="kpi" style="--accent:{color}"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


kpi_card(cols[0], "进店人数", s["进店人数"], "IN crossing count", "#43e8d8")
kpi_card(cols[1], "离店人数", s["离店人数"], "OUT crossing count", "#5b9dff")
kpi_card(cols[2], "净流入", s["净流入"], "IN − OUT", "#b47cff")
kpi_card(cols[3], "排队告警", s["排队告警"], f"阈值 {queue_threshold} 人", "#ffb048")
kpi_card(cols[4], "平均停留", s["平均区域停留(s)"], "秒 / 区域访问", "#4ee6a8")
kpi_card(cols[5], "处理帧率", s["平均处理帧率(FPS)"], f"视频 {bundle.fps:.1f} FPS", "#ff7c9c")

tab_video, tab_heat, tab_trend, tab_alert, tab_info = st.tabs(
    ["🎞 实时画面", "🌡 区域热力", "📈 统计趋势", "🚨 告警日志", "⚙ 算法说明"]
)

with tab_video:
    left, right = st.columns([2.4, 1])
    frame_idx = st.slider("时间轴（帧）", 0, len(bundle.frames) - 1, min(len(bundle.frames) - 1, 120), key="frame_slider")
    current = bundle.frames[frame_idx]
    image_slot = st.empty()
    image_slot.image(bundle.frame_jpegs[frame_idx], use_container_width=True, caption=f"第 {frame_idx} 帧 · {current.timestamp:.1f}s · 检测 {current.metric.detections} 人")
    with right:
        st.subheader("当前帧状态")
        st.metric("在场人数", current.metric.occupancy)
        st.metric("排队人数", current.metric.queue_count, delta="超限" if current.metric.queue_alert else None)
        st.metric("瞬时推理帧率", f"{current.metric.instant_fps:.1f} FPS")
        st.metric("累计进 / 出", f"{bundle.summary['进店人数']} / {bundle.summary['离店人数']}")
        st.info("青色虚线为出入口门禁线，彩色多边形为功能区；橙色尾迹表示行人运动轨迹。")
        if st.button("▶ 播放当前片段（约 20 秒）"):
            end = min(len(bundle.frames), frame_idx + int(20 * bundle.fps))
            for i in range(frame_idx, end):
                image_slot.image(bundle.frame_jpegs[i], use_container_width=True,
                                 caption=f"第 {i} 帧 · {bundle.frames[i].timestamp:.1f}s")
                time.sleep(1.0 / max(bundle.fps, 1.0))
            st.success("片段播放结束")

with tab_heat:
    h1, h2 = st.columns([2.4, 1])
    h1.image(bundle.frame_jpegs[frame_idx], use_container_width=True, caption="当前帧 · 检测框与轨迹")
    h1.image(
        __import__("cv2").imencode(".jpg", bundle.frames[frame_idx].heat_overlay)[1].tobytes(),
        use_container_width=True,
        caption="同一帧 · 人流密度热力叠加（红=高密度）",
    )
    with h2:
        st.subheader("区域停留统计")
        st.dataframe(bundle.zones, use_container_width=True, hide_index=True)
        st.caption("热力图由行人脚底坐标累积后经高斯平滑得到，颜色越暖代表人流密度越高。")

with tab_trend:
    st.subheader("客流时序变化（每秒）")
    st.line_chart(bundle.timeline.set_index("时间(s)")[["进店", "离店", "在场", "排队人数"]], height=320)
    st.subheader("各功能区访问与停留")
    st.bar_chart(bundle.zones.set_index("区域")[["访问次数", "累计停留(s)"]], height=280)
    st.caption(f"共记录 {len(bundle.crossings)} 次有效越线事件，{len(bundle.alerts)} 次排队超限告警。")

with tab_alert:
    st.subheader("告警与越线事件日志")
    if bundle.alerts.empty:
        st.success("当前参数下未触发排队超限告警。")
    else:
        st.dataframe(bundle.alerts, use_container_width=True, hide_index=True)
    st.markdown("#### 越线事件明细")
    if bundle.crossings.empty:
        st.info("未检测到有效越线事件，可尝试降低置信度或调整分析时长。")
    else:
        st.dataframe(bundle.crossings.head(100), use_container_width=True, hide_index=True)

with tab_info:
    st.subheader("技术链路")
    st.markdown(
        """
        1. **检测**：YOLOv8 在 COCO 上预训练，仅保留 `person` 类（class 0）。
        2. **追踪**：ByteTrack 基于检测框与轨迹的关联，为每位顾客分配稳定 ID，解决同一个人被重复计数的问题。
        3. **越线计数**：以脚底中心点计算其相对门禁直线的有向叉积；连续两帧异侧且位移合理时判定一次穿越，依据内侧符号区分进/出，并设置冷却时间防抖。
        4. **区域分析**：射线法判断脚底点是否落入多边形功能区，记录进入时刻与离开时刻，累计停留时长；访问次数按 ID 去重。
        5. **热力图**：将全程脚底坐标累积为二维计数图，经高斯核平滑与 JET 伪彩映射后叠加到画面。
        6. **排队告警**：排队区内人数连续超过阈值且持续若干帧时触发告警，带冷却时间避免日志刷屏。
        """
    )
    st.subheader("运行参数")
    st.json(
        {
            "video": video_name,
            "model": model_name,
            "conf": conf,
            "iou": iou,
            "bytetrack": use_tracking,
            "queue_threshold": queue_threshold,
            "resolution": f"{bundle.width}×{bundle.height}",
            "source_fps": bundle.fps,
            "processed_frames": len(bundle.frames),
        }
    )
