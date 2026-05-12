# --------------------------- 配置类 ---------------------------
class Config:
    """应用程序配置类"""

    # 窗口设置
    WINDOW_MIN_WIDTH = 1000
    WINDOW_MIN_HEIGHT = 700
    WINDOW_DEFAULT_WIDTH = 1200
    WINDOW_DEFAULT_HEIGHT = 800
    # 颜色主题 (蓝色系)
    PRIMARY_COLOR = "#1e88e5"
    PRIMARY_LIGHT = "#64b5f6"
    PRIMARY_DARK = "#1565c0"
    SECONDARY_COLOR = "#42a5f5"
    ACCENT_COLOR = "#2979ff"
    BACKGROUND_COLOR = "#f5fbff"
    SURFACE_COLOR = "#ffffff"
    TEXT_PRIMARY = "#212121"
    TEXT_SECONDARY = "#757575"
    ERROR_COLOR = "#f44336"
    SUCCESS_COLOR = "#4caf50"
    WARNING_COLOR = "#ff9800"

    # 表格设置
    TABLE_HEADERS = {
        'detection': ["类别", "置信度", "位置"],
        'record': ["时间", "来源", "类别", "置信度", "位置"]
    }

    # 图像设置
    IMAGE_PREVIEW_SIZE = (400, 300)

    # 模型参数
    DEFAULT_IMAGE_SIZE = 640
    MIN_IMAGE_SIZE = 320
    MAX_IMAGE_SIZE = 1280
    IMAGE_SIZE_STEP = 32
    DEFAULT_CONFIDENCE = 75  # 百分比
    DEFAULT_IOU = 45  # 百分比
    SLIDER_RANGE = (10, 100)

    # 滚动条样式
    SCROLLBAR_STYLE = """
        QScrollBar:vertical {
            background: #f1f1f1;
            width: 12px;
            margin: 0px 0px 0px 0px;
        }
        QScrollBar::handle:vertical {
            background: #3498db;
            min-height: 20px;
            border-radius: 6px;
        }
        QScrollBar::add-line:vertical {
            border: none;
            background: none;
            height: 0px;
            subcontrol-position: bottom;
            subcontrol-origin: margin;
        }
        QScrollBar::sub-line:vertical {
            border: none;
            background: none;
            height: 0px;
            subcontrol-position: top;
            subcontrol-origin: margin;
        }
        QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {
            border: none;
            width: 0px;
            height: 0px;
            background: none;
        }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
            background: none;
        }
    """