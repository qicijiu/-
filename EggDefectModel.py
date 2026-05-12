import random
import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtCore import Qt


class EggDefectModel:
    """鸡蛋缺陷检测的模拟模型类 (YOLOv11/X)"""

    def __init__(self):
        self.model_loaded = False
        self.confidence_threshold = 0.5
        self.class_names = {
            0: "brown-egg-dirty",
            1: "brown-egg",
            2: "brown-egg-crack",
            3: "white-egg",
            4: "white-egg-crack",
            5: "white-egg-dirty"
        }

    def load_model(self):
        """模拟模型加载过程"""
        self.model_loaded = True
        return True

    def predict(self, image):
        """模拟检测过程，返回随机的边界框和类别"""
        if not self.model_loaded:
            raise Exception("模型未加载")

        height, width = image.shape[:2]
        results = []

        num_detections = random.randint(5, 10)

        for _ in range(num_detections):
            egg_size = random.randint(100, 200)
            x_center = random.randint(egg_size // 2, width - egg_size // 2)
            y_center = random.randint(egg_size // 2, height - egg_size // 2)

            x1 = max(0, x_center - egg_size // 2)
            y1 = max(0, y_center - egg_size // 2)
            x2 = min(width, x_center + egg_size // 2)
            y2 = min(height, y_center + egg_size // 2)

            class_id = random.choices(list(self.class_names.keys()), weights=[0.5, 0.15, 0.15, 0.1, 0.1])[0]
            confidence = random.uniform(0.65, 0.98)

            if confidence > self.confidence_threshold:
                results.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': confidence,
                    'class': class_id,
                    'class_name': self.class_names[class_id]
                })

        return results

    def set_confidence_threshold(self, threshold):
        self.confidence_threshold = threshold


class DetectionRenderer:
    """检测结果渲染器，用于在不修改原图的情况下绘制边界框"""

    def __init__(self):
        # 定义不同类别的颜色
        self.class_colors = {
            "brown-egg-dirty": QColor(139, 69, 19),  # 棕色
            "brown-egg": QColor(205, 133, 63),  # 浅棕色
            "brown-egg-crack": QColor(165, 42, 42),  # 红棕色
            "white-egg": QColor(255, 255, 255),  # 白色
            "white-egg-crack": QColor(220, 220, 220),  # 浅灰色
            "white-egg-dirty": QColor(169, 169, 169)  # 灰色
        }

        # 边框样式
        self.box_thickness = 3
        self.text_size = 12
        self.text_margin = 5

    def draw_detections_on_pixmap(self, original_pixmap, detections):
        """
        在QPixmap上绘制检测结果，不修改原图

        Args:
            original_pixmap: 原始图像的QPixmap
            detections: 检测结果列表

        Returns:
            带有检测框的新QPixmap
        """
        # 创建原图的副本
        result_pixmap = QPixmap(original_pixmap)

        # 创建QPainter来绘制
        painter = QPainter(result_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        # 设置字体
        font = painter.font()
        font.setPointSize(self.text_size)
        font.setBold(True)
        painter.setFont(font)

        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']

            # 获取类别对应的颜色
            color = self.class_colors.get(class_name, QColor(255, 0, 0))

            # 设置画笔
            pen = QPen(color, self.box_thickness)
            painter.setPen(pen)

            # 绘制边界框
            x1, y1, x2, y2 = map(int, bbox)
            painter.drawRect(x1, y1, x2 - x1, y2 - y1)

            # 准备标签文本
            label = f"{class_name} {confidence:.2f}"

            # 计算文本尺寸
            text_rect = painter.boundingRect(0, 0, 0, 0, Qt.AlignLeft, label)
            text_width = text_rect.width()
            text_height = text_rect.height()

            # 绘制文本背景
            bg_rect = [x1, y1 - text_height - self.text_margin * 2,
                       text_width + self.text_margin * 2, text_height + self.text_margin * 2]

            painter.fillRect(bg_rect[0], bg_rect[1], bg_rect[2], bg_rect[3], color)

            # 绘制文本
            painter.setPen(QColor(255, 255, 255))  # 白色文字
            painter.drawText(x1 + self.text_margin, y1 - self.text_margin, label)

        painter.end()
        return result_pixmap

    def draw_detections_on_image(self, original_image, detections):
        """
        在numpy图像上绘制检测结果，不修改原图

        Args:
            original_image: 原始numpy图像 (BGR格式)
            detections: 检测结果列表

        Returns:
            带有检测框的新numpy图像
        """
        # 创建原图的副本
        result_image = original_image.copy()

        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']

            # 获取类别对应的颜色 (BGR格式)
            color = self.class_colors.get(class_name, QColor(255, 0, 0))
            bgr_color = (color.blue(), color.green(), color.red())

            # 绘制边界框
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(result_image, (x1, y1), (x2, y2), bgr_color, self.box_thickness)

            # 准备标签文本
            label = f"{class_name} {confidence:.2f}"

            # 计算文本尺寸
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

            # 绘制文本背景
            cv2.rectangle(result_image,
                          (x1, y1 - text_height - baseline - 10),
                          (x1 + text_width, y1),
                          bgr_color, -1)

            # 绘制文本
            cv2.putText(result_image, label,
                        (x1, y1 - baseline - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return result_image


# 使用示例
def example_usage():
    """使用示例"""
    # 创建模型和渲染器
    model = EggDefectModel()
    renderer = DetectionRenderer()

    # 加载模型
    model.load_model()

    # 假设有一个QPixmap图像
    original_pixmap = QPixmap("path/to/your/image.jpg")

    # 模拟检测
    # 注意：这里需要将QPixmap转换为numpy数组进行检测
    # 在实际使用中，你可能需要从文件加载图像或使用摄像头图像
    image_np = None  # 这里需要实现QPixmap到numpy的转换

    if image_np is not None:
        detections = model.predict(image_np)

        # 在不修改原图的情况下绘制检测结果
        result_pixmap = renderer.draw_detections_on_pixmap(original_pixmap, detections)

        # 现在result_pixmap包含检测框，而original_pixmap保持不变
        return result_pixmap

    return original_pixmap


# 辅助函数：QPixmap和numpy数组之间的转换
def pixmap_to_numpy(pixmap):
    """将QPixmap转换为numpy数组"""
    image = pixmap.toImage()
    width = image.width()
    height = image.height()

    ptr = image.bits()
    ptr.setsize(image.byteCount())
    arr = np.array(ptr).reshape(height, width, 4)  # RGBA

    # 转换为BGR
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return bgr


def numpy_to_pixmap(image_np):
    """将numpy数组转换为QPixmap"""
    height, width, channel = image_np.shape
    bytes_per_line = 3 * width

    # 确保是BGR格式
    if channel == 3:
        rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
        return QPixmap.fromImage(image)
    else:
        # 如果是RGBA
        image = QImage(image_np.data, width, height, bytes_per_line, QImage.Format_RGBA8888)
        return QPixmap.fromImage(image)