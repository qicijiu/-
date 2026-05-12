import numpy as np
from PIL import Image
from ultralytics import YOLO
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QTableWidget, QTableWidgetItem,
    QProgressBar, QDialog, QHeaderView, QLineEdit, QMessageBox, QComboBox,
    QSizePolicy, QScrollArea, QGridLayout, QCheckBox, QFrame, QTextEdit
)

# --------------------------- 检测模型类 ---------------------------
class DetectionModel:
    """检测模型管理类，负责模型加载和预测"""

    def __init__(self):
        self.model = None
        self.current_weight_path = None

    def load_model(self, weight_path):
        """加载模型，只有在权重文件改变时才重新加载"""
        if weight_path and weight_path != self.current_weight_path:
            try:
                self.model = YOLO(weight_path)
                self.current_weight_path = weight_path
                return True
            except Exception as e:
                QMessageBox.critical(None, "错误", f"模型加载失败: {str(e)}")
                return False
        return self.model is not None

    def detect_image(self, image_path, params):
        """检测图像并返回结果"""
        if not self.model:
            if not self.load_model(params['weight_path']):
                raise Exception("模型加载失败")

        image = Image.open(image_path)
        img_np = np.array(image)

        results = self.model.predict(
            source=img_np,
            imgsz=params['img_size'],
            conf=params['conf'],
            iou=params['iou'],
            device=params['device']
        )

        return results[0]

