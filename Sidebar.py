import os
from ultralytics import YOLO
import requests
from openai import OpenAI
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QTableWidget, QTableWidgetItem,
    QProgressBar, QDialog, QHeaderView, QLineEdit, QMessageBox, QComboBox,
    QSizePolicy, QScrollArea, QGridLayout, QCheckBox, QFrame, QTextEdit
)
from PySide6.QtGui import (
    QPixmap, QFont, QImage, QPainter, QColor, QCursor, QPen, QIcon
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QSize, QTimer, QPoint, QSettings, QPropertyAnimation,
    QEasingCurve, QRect
)


from Config import Config
from DeviceInfo import DeviceInfo


# --------------------------- 自适应侧边栏 ---------------------------
class Sidebar(QWidget):
    """自适应侧边栏组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.weight_path = None
        self.init_ui()

    def init_ui(self):
        """初始化UI组件"""
        layout = QVBoxLayout()
        layout.setSpacing(15)
        layout.setContentsMargins(15, 20, 15, 20)

        # 标题
        title = QLabel("模型配置")
        title.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        title.setStyleSheet(f"color: {Config.TEXT_PRIMARY}; margin-bottom: 20px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # 权重文件选择
        weight_group = QWidget()
        weight_layout = QVBoxLayout(weight_group)
        weight_layout.setSpacing(8)

        self.weight_label = QLabel("YOLO权重文件")
        self.weight_label.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        self.weight_btn = QPushButton("选择权重文件")
        self.weight_btn.setMinimumHeight(35)
        self.weight_btn.clicked.connect(self.select_weight)

        weight_layout.addWidget(self.weight_label)
        weight_layout.addWidget(self.weight_btn)
        layout.addWidget(weight_group)

        # 分隔线
        line = QWidget()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {Config.PRIMARY_LIGHT}; margin: 15px 0; opacity: 0.3;")
        layout.addWidget(line)

        # 参数设置
        self.create_parameter_section(layout, "图像尺寸", Config.MIN_IMAGE_SIZE, Config.MAX_IMAGE_SIZE,
                                      Config.DEFAULT_IMAGE_SIZE, self.update_img_size)
        self.create_parameter_section(layout, "置信度阈值", *Config.SLIDER_RANGE,
                                      Config.DEFAULT_CONFIDENCE, self.update_conf)
        self.create_parameter_section(layout, "IoU阈值", *Config.SLIDER_RANGE,
                                      Config.DEFAULT_IOU, self.update_iou)

        layout.addSpacing(20)

        # 设备信息
        device_group = QWidget()
        device_layout = QVBoxLayout(device_group)
        device_layout.setSpacing(8)

        device_title = QLabel("系统信息")
        device_title.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
        device_title.setStyleSheet(f"color: {Config.TEXT_PRIMARY};")

        self.device_label = QLabel()
        self.device_label.setFont(QFont("Microsoft YaHei", 10))
        self.device_label.setWordWrap(True)
        self.update_device_info()

        device_layout.addWidget(device_title)
        device_layout.addWidget(self.device_label)
        layout.addWidget(device_group)

        layout.addStretch()
        self.setLayout(layout)
        self.apply_styles()

    def create_parameter_section(self, parent_layout, name, min_val, max_val, default_val, callback):
        """创建参数设置部分"""
        group = QWidget()
        layout = QVBoxLayout(group)
        layout.setSpacing(8)

        label = QLabel(f"{name}: {default_val}")
        label.setFont(QFont("Microsoft YaHei", 10))

        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(default_val)
        slider.valueChanged.connect(lambda v: callback(v, label, name))

        layout.addWidget(label)
        layout.addWidget(slider)
        parent_layout.addWidget(group)

        # 存储引用
        setattr(self, f"{name.replace(' ', '_').lower()}_slider", slider)
        setattr(self, f"{name.replace(' ', '_').lower()}_label", label)

    def apply_styles(self):
        """应用蓝色系样式"""
        self.setStyleSheet(f"""
            QWidget {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {Config.BACKGROUND_COLOR}, stop:1 {Config.SURFACE_COLOR});
                border-radius: 12px;
                border: 1px solid {Config.PRIMARY_LIGHT};
            }}
            QLabel {{
                color: {Config.TEXT_PRIMARY};
                font-size: 14px;
            }}
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {Config.PRIMARY_COLOR}, stop:1 {Config.PRIMARY_DARK});
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px 12px;
                font-weight: bold;
                font-size: 13px;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {Config.SECONDARY_COLOR}, stop:1 {Config.PRIMARY_COLOR});
            }}
            QPushButton:pressed {{
                background: {Config.PRIMARY_DARK};
            }}
            QSlider::groove:horizontal {{
                border: 1px solid {Config.PRIMARY_LIGHT};
                height: 6px;
                background: {Config.BACKGROUND_COLOR};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {Config.PRIMARY_COLOR}, stop:1 {Config.ACCENT_COLOR});
                border: 1px solid {Config.PRIMARY_DARK};
                width: 16px;
                margin: -6px 0;
                border-radius: 8px;
            }}
            QSlider::sub-page:horizontal {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {Config.PRIMARY_COLOR}, stop:1 {Config.ACCENT_COLOR});
                border-radius: 3px;
            }}
        """)

    def update_img_size(self, value, label, name):
        label.setText(f"{name}: {value}")

    def update_conf(self, value, label, name):
        label.setText(f"{name}: {value / 100:.2f}")

    def update_iou(self, value, label, name):
        label.setText(f"{name}: {value / 100:.2f}")

    def select_weight(self):
        """选择权重文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择YOLO权重文件", "", "PyTorch权重 (*.pt);;所有文件 (*)"
        )
        if file_path:
            self.weight_path = file_path
            filename = os.path.basename(file_path)
            if len(filename) > 20:
                filename = filename[:17] + "..."
            self.weight_label.setText(f"权重: {filename}")
            QMessageBox.information(self, "成功", f"已加载权重文件: {os.path.basename(file_path)}")

    def update_device_info(self):
        """更新设备信息"""
        self.device_label.setText(DeviceInfo.get_device_info_text())
        self.device_label.setStyleSheet(DeviceInfo.get_device_info_style())

    def get_detection_params(self):
        """获取检测参数"""
        return {
            'img_size': getattr(self, '图像尺寸_slider').value(),
            'conf': getattr(self, '置信度阈值_slider').value() / 100,
            'iou': getattr(self, 'iou阈值_slider').value() / 100,
            'device': DeviceInfo.get_device(),
            'weight_path': self.weight_path
        }

