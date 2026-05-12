
import numpy as np
import cv2
import datetime
import time
from ultralytics import YOLO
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


# --------------------------- 摄像头相关类 ---------------------------
class CameraDetectThread(QThread):
    """优化的摄像头检测线程，添加帧率控制和性能优化"""
    frame_detected = Signal(np.ndarray, list, dict)  # 添加统计信息
    finished = Signal()
    error_occurred = Signal(str)

    def __init__(self, model, params, announcer):
        super().__init__()
        self.model = model
        self.params = params
        self.announcer = announcer
        self.running = True
        self.target_fps = 20  # 目标帧率
        self.frame_interval = 1.0 / self.target_fps

    def run(self):
        """线程运行函数，处理摄像头帧并进行检测"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.error_occurred.emit("无法打开摄像头")
            self.finished.emit()
            return

        # 设置摄像头分辨率
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # 播报摄像头启动
        self.announcer.speak_status("camera_start")

        detection_count = 0
        last_frame_time = time.time()

        while self.running:
            current_time = time.time()
            elapsed = current_time - last_frame_time

            # 帧率控制
            if elapsed < self.frame_interval:
                time.sleep(self.frame_interval - elapsed)

            last_frame_time = time.time()

            ret, frame = cap.read()
            if not ret:
                self.error_occurred.emit("无法读取摄像头帧")
                break

            try:
                results = self.model.predict(
                    source=frame,
                    imgsz=self.params['img_size'],
                    conf=self.params['conf'],
                    iou=self.params['iou'],
                    device=self.params['device'],
                    verbose=False  # 减少控制台输出
                )

                annotated_frame = results[0].plot()
                detection_info = []
                stats = {'total': 0, 'good': 0, 'bad': 0}

                for det in results[0].boxes:
                    x1, y1, x2, y2 = map(int, det.xyxy[0].cpu().numpy())
                    confidence = float(det.conf[0])
                    cls = int(det.cls[0])
                    class_name = self.model.names[cls]

                    detection_info.append({
                        'class': class_name,
                        'confidence': confidence,
                        'bbox': [x1, y1, x2, y2]
                    })

                    # 统计信息
                    stats['total'] += 1
                    if class_name in ["brown-egg", "white-egg"]:
                        stats['good'] += 1
                    else:
                        stats['bad'] += 1

                # 在帧上绘制统计信息
                self.draw_stats_on_frame(annotated_frame, stats)

                self.frame_detected.emit(annotated_frame, detection_info, stats)

                # 每30帧播报一次检测结果
                detection_count += 1
                if detection_count % 30 == 0 and detection_info:
                    self.announcer.speak(f"实时检测中，当前画面有{stats['total']}个鸡蛋")

            except Exception as e:
                print(f"检测错误: {e}")

        cap.release()
        self.announcer.speak_status("camera_stop")
        self.finished.emit()

    def draw_stats_on_frame(self, frame, stats):
        """在帧上绘制统计信息"""
        h, w = frame.shape[:2]

        # 创建半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 110), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # 绘制文字
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, f"Total: {stats['total']}", (20, 40),
                    font, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Good: {stats['good']}", (20, 70),
                    font, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Bad: {stats['bad']}", (20, 100),
                    font, 0.7, (0, 0, 255), 2)

    def stop(self):
        """停止线程"""
        self.running = False


class CameraDialog(QDialog):
    """摄像头检测对话框，显示实时检测结果"""

    def __init__(self, model, params, record_table, announcer):
        super().__init__()
        self.model = model
        self.params = params
        self.record_table = record_table
        self.announcer = announcer
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("实时摄像头检测")
        self.setMinimumSize(600, 500)
        self.setStyleSheet(f"""
            QDialog {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 {Config.PRIMARY_COLOR}, stop:1 {Config.PRIMARY_DARK});
            }}
        """)

        main_layout = QVBoxLayout()

        # 标题
        title = QLabel("🔍 实时摄像头检测")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        title.setStyleSheet("color: white; margin: 20px;")
        main_layout.addWidget(title)

        # 视频显示区域
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("""
            QLabel {
                background: black;
                border: 3px solid white;
                border-radius: 10px;
                margin: 10px;
            }
        """)
        main_layout.addWidget(self.label)

        # 控制按钮
        button_layout = QHBoxLayout()
        self.stop_btn = QPushButton("停止检测")
        self.stop_btn.setStyleSheet(f"""
            QPushButton {{
                background: #ff6b6b;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 30px;
                font-size: 14px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background: #ff5252;
            }}
        """)
        self.stop_btn.clicked.connect(self.stop_detection)
        button_layout.addWidget(self.stop_btn)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)

        # 启动检测线程
        self.thread = CameraDetectThread(self.model, self.params, self.announcer)
        self.thread.frame_detected.connect(self.update_frame)
        self.thread.finished.connect(self.close)
        self.thread.start()

    def update_frame(self, frame, detection_info):
        """更新摄像头帧显示"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.label.width() - 20, self.label.height() - 20,
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.label.setPixmap(pixmap)

        self._record_detections(detection_info)

    def _record_detections(self, detection_info):
        """记录检测结果到表格"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for det in detection_info:
            row = self.record_table.rowCount()
            self.record_table.insertRow(row)

            self.record_table.setItem(row, 0, QTableWidgetItem(timestamp))
            self.record_table.setItem(row, 1, QTableWidgetItem("摄像头"))
            self.record_table.setItem(row, 2, QTableWidgetItem(det['class']))
            self.record_table.setItem(row, 3, QTableWidgetItem(f"{det['confidence']:.2f}"))
            self.record_table.setItem(row, 4, QTableWidgetItem(str(det['bbox'])))

    def stop_detection(self):
        """停止检测"""
        self.thread.stop()
        self.close()

    def closeEvent(self, event):
        """关闭窗口时停止线程"""
        self.thread.stop()
        self.thread.wait()
        event.accept()

