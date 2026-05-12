from ultralytics import YOLO
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton,
    QSizePolicy, QScrollArea)
from PySide6.QtCore import (
    Qt,QPoint, QSettings, QPropertyAnimation,
    QEasingCurve, QRect
)
class ScrollableImageLabel(QWidget):
    """可滚动的图片标签，支持缩放和上下滑动"""

    def __init__(self):
        super().__init__()
        self.original_pixmap = None
        self.current_scale = 1.0
        self.dragging = False
        self.last_drag_pos = QPoint()
        self.scroll_offset = QPoint(0, 0)
        self.max_scroll_offset = QPoint(0, 0)

        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 创建滚动区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollBar:vertical {
                background: #f0f0f0;
                width: 12px;
                margin: 0px;
                border-radius: 6px;
            }
            QScrollBar::handle:vertical {
                background: #c0c0c0;
                border-radius: 6px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #a0a0a0;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
            }
        """)

        # 创建图片容器
        self.image_container = QWidget()
        self.image_layout = QVBoxLayout(self.image_container)
        self.image_layout.setAlignment(Qt.AlignCenter)
        self.image_layout.setContentsMargins(10, 10, 10, 10)

        # 创建图片标签
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(100, 100)
        self.image_label.setStyleSheet("""
            QLabel {
                background: #fafafa;
                border: 1px solid #ddd;
                border-radius: 4px;
            }
        """)
        self.image_label.setText("请上传图片")

        self.image_layout.addWidget(self.image_label)
        self.scroll_area.setWidget(self.image_container)
        layout.addWidget(self.scroll_area)

        # 添加缩放控制按钮
        control_layout = QHBoxLayout()
        control_layout.addStretch()

        self.zoom_in_btn = QPushButton("🔍+")
        self.zoom_in_btn.setFixedSize(30, 30)
        self.zoom_in_btn.setStyleSheet("""
            QPushButton {
                background: #e3f2fd;
                border: 1px solid #90caf9;
                border-radius: 4px;
                font-size: 12px;
            }
            QPushButton:hover {
                background: #bbdefb;
            }
        """)
        self.zoom_in_btn.clicked.connect(self.zoom_in)

        self.zoom_out_btn = QPushButton("🔍-")
        self.zoom_out_btn.setFixedSize(30, 30)
        self.zoom_out_btn.setStyleSheet("""
            QPushButton {
                background: #e3f2fd;
                border: 1px solid #90caf9;
                border-radius: 4px;
                font-size: 12px;
            }
            QPushButton:hover {
                background: #bbdefb;
            }
        """)
        self.zoom_out_btn.clicked.connect(self.zoom_out)

        self.reset_zoom_btn = QPushButton("↺")
        self.reset_zoom_btn.setFixedSize(30, 30)
        self.reset_zoom_btn.setStyleSheet("""
            QPushButton {
                background: #fff3e0;
                border: 1px solid #ffcc80;
                border-radius: 4px;
                font-size: 12px;
            }
            QPushButton:hover {
                background: #ffe0b2;
            }
        """)
        self.reset_zoom_btn.clicked.connect(self.reset_zoom)

        control_layout.addWidget(self.zoom_in_btn)
        control_layout.addWidget(self.zoom_out_btn)
        control_layout.addWidget(self.reset_zoom_btn)
        control_layout.addStretch()

        layout.addLayout(control_layout)

    def setPixmap(self, pixmap):
        """设置图片"""
        self.original_pixmap = pixmap
        self.current_scale = 1.0
        self.scroll_offset = QPoint(0, 0)
        self.update_display()

    def update_display(self):
        """更新显示"""
        if self.original_pixmap:
            # 计算缩放后的尺寸
            scaled_size = self.original_pixmap.size() * self.current_scale
            scaled_pixmap = self.original_pixmap.scaled(
                scaled_size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.image_label.setPixmap(scaled_pixmap)

            # 更新最大滚动偏移量
            self.update_scroll_limits()

    def update_scroll_limits(self):
        """更新滚动限制"""
        if not self.original_pixmap:
            return

        # 获取滚动区域和图片的尺寸
        viewport_size = self.scroll_area.viewport().size()
        image_size = self.original_pixmap.size() * self.current_scale

        # 计算最大滚动偏移量
        self.max_scroll_offset = QPoint(
            max(0, image_size.width() - viewport_size.width()) // 2,
            max(0, image_size.height() - viewport_size.height()) // 2
        )

    def zoom_in(self):
        """放大图片"""
        if self.original_pixmap:
            self.current_scale *= 1.2
            self.current_scale = min(5.0, self.current_scale)  # 限制最大缩放
            self.update_display()

    def zoom_out(self):
        """缩小图片"""
        if self.original_pixmap:
            self.current_scale *= 0.8
            self.current_scale = max(0.1, self.current_scale)  # 限制最小缩放
            self.update_display()

    def reset_zoom(self):
        """重置缩放"""
        if self.original_pixmap:
            self.current_scale = 1.0
            self.scroll_offset = QPoint(0, 0)
            self.update_display()
            # 滚动到顶部
            self.scroll_area.verticalScrollBar().setValue(0)
            self.scroll_area.horizontalScrollBar().setValue(0)

    def wheelEvent(self, event):
        """鼠标滚轮事件 - 缩放"""
        if self.original_pixmap:
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_in()
            else:
                self.zoom_out()

    def clear(self):
        """清空图片"""
        self.original_pixmap = None
        self.image_label.clear()
        self.image_label.setText("请上传图片")

