from ultralytics import YOLO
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

# --------------------------- 可缩放图像标签 ---------------------------
class ZoomableImageLabel(QLabel):
    """支持缩放和拖动的图像标签"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.original_pixmap = None
        self.scaled_pixmap = None
        self.scale_factor = 1.0
        self.dragging = False
        self.last_mouse_pos = QPoint()
        self.offset = QPoint(0, 0)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: #f5f5f5; border: 1px solid #ddd;")
        self.setMinimumSize(200, 200)

    def setPixmap(self, pixmap):
        """设置图像"""
        self.original_pixmap = pixmap
        self.scale_factor = 1.0
        self.offset = QPoint(0, 0)
        self.update_display()

    def update_display(self):
        """更新显示"""
        if self.original_pixmap:
            # 计算缩放后的尺寸
            scaled_size = self.original_pixmap.size() * self.scale_factor
            self.scaled_pixmap = self.original_pixmap.scaled(
                scaled_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )

            # 创建显示图像（考虑偏移）
            display_pixmap = QPixmap(self.size())
            display_pixmap.fill(Qt.white)

            painter = QPainter(display_pixmap)

            # 计算绘制位置（居中 + 偏移）
            x = (self.width() - self.scaled_pixmap.width()) // 2 + self.offset.x()
            y = (self.height() - self.scaled_pixmap.height()) // 2 + self.offset.y()

            painter.drawPixmap(x, y, self.scaled_pixmap)
            painter.end()

            super().setPixmap(display_pixmap)

    def wheelEvent(self, event):
        """鼠标滚轮缩放"""
        if self.original_pixmap:
            old_scale = self.scale_factor

            # 计算缩放因子
            if event.angleDelta().y() > 0:
                self.scale_factor *= 1.1
            else:
                self.scale_factor *= 0.9

            # 限制缩放范围
            self.scale_factor = max(0.1, min(5.0, self.scale_factor))

            # 更新显示
            self.update_display()
            event.accept()

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.LeftButton and self.scaled_pixmap:
            self.dragging = True
            self.last_mouse_pos = event.pos()
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if self.dragging and self.scaled_pixmap:
            delta = event.pos() - self.last_mouse_pos
            self.last_mouse_pos = event.pos()
            self.offset += delta

            # 限制偏移范围
            max_offset_x = max(0, (self.scaled_pixmap.width() - self.width()) // 2)
            max_offset_y = max(0, (self.scaled_pixmap.height() - self.height()) // 2)

            self.offset.setX(max(-max_offset_x, min(max_offset_x, self.offset.x())))
            self.offset.setY(max(-max_offset_y, min(max_offset_y, self.offset.y())))

            self.update_display()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.LeftButton:
            self.dragging = False
            self.setCursor(QCursor(Qt.ArrowCursor))
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def resizeEvent(self, event):
        """大小改变事件"""
        self.update_display()
        super().resizeEvent(event)

    def reset_view(self):
        """重置视图"""
        self.scale_factor = 1.0
        self.offset = QPoint(0, 0)
        self.update_display()

