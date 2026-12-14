"""RetailFlow 核心算法包。"""

from .config import AppConfig, Zone
from .detector import PersonDetector, PersonTrack
from .analytics import FootfallAnalyzer, FrameMetrics, Alert
from .pipeline import VideoPipeline, AnalysisBundle, ProcessedFrame

__all__ = [
    "AppConfig",
    "Zone",
    "PersonDetector",
    "PersonTrack",
    "FootfallAnalyzer",
    "FrameMetrics",
    "Alert",
    "VideoPipeline",
    "AnalysisBundle",
    "ProcessedFrame",
]
