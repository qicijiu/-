# DetectionRenderer.py
import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont
from PySide6.QtCore import Qt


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
            bg_x = x1
            bg_y = y1 - text_height - self.text_margin * 2
            bg_width = text_width + self.text_margin * 2
            bg_height = text_height + self.text_margin * 2

            # 确保文本背景不会超出图像边界
            if bg_y < 0:
                bg_y = y2  # 如果顶部空间不够，放在框下面

            painter.fillRect(bg_x, bg_y, bg_width, bg_height, color)

            # 绘制文本
            painter.setPen(QColor(255, 255, 255))  # 白色文字
            text_x = bg_x + self.text_margin
            text_y = bg_y + text_height + self.text_margin - 2
            painter.drawText(text_x, text_y, label)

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
            bg_y = y1 - text_height - baseline - 10
            if bg_y < 0:
                bg_y = y2  # 如果顶部空间不够，放在框下面

            cv2.rectangle(result_image,
                          (x1, bg_y),
                          (x1 + text_width, bg_y + text_height + baseline + 10),
                          bgr_color, -1)

            # 绘制文本
            cv2.putText(result_image, label,
                        (x1, bg_y + text_height + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return result_image

    def highlight_detection(self, original_pixmap, detection, highlight_color=QColor(255, 165, 0)):
        """
        高亮显示特定的检测框

        Args:
            original_pixmap: 原始图像的QPixmap
            detection: 要高亮的检测结果
            highlight_color: 高亮颜色

        Returns:
            带有高亮框的新QPixmap
        """
        # 创建原图的副本
        result_pixmap = QPixmap(original_pixmap)

        # 创建QPainter来绘制
        painter = QPainter(result_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        # 设置高亮画笔（更粗的边框）
        pen = QPen(highlight_color, 4)
        painter.setPen(pen)

        # 绘制高亮框
        bbox = detection['bbox']
        x1, y1, x2, y2 = map(int, bbox)
        painter.drawRect(x1, y1, x2 - x1, y2 - y1)

        # 设置字体
        font = painter.font()
        font.setPointSize(self.text_size + 2)  # 稍大一点的字体
        font.setBold(True)
        painter.setFont(font)

        # 绘制高亮标签
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        text_rect = painter.boundingRect(0, 0, 0, 0, Qt.AlignLeft, label)
        text_width = text_rect.width()
        text_height = text_rect.height()

        # 绘制文本背景
        bg_x = x1
        bg_y = y1 - text_height - self.text_margin * 2
        if bg_y < 0:
            bg_y = y2

        painter.fillRect(bg_x, bg_y, text_width + self.text_margin * 2,
                         text_height + self.text_margin * 2, highlight_color)

        # 绘制文本
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(bg_x + self.text_margin, bg_y + text_height + self.text_margin - 2, label)

        painter.end()
        return result_pixmap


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