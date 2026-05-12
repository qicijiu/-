import time
from ultralytics import YOLO
from PySide6.QtCore import (
    Qt, QThread, Signal, QSize, QTimer, QPoint, QSettings, QPropertyAnimation,
    QEasingCurve, QRect
)
class DefectDetectionThread(QThread):
    """用于异步执行缺陷检测的线程，包含进度更新"""
    progress_update = Signal(int)
    finished = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, model, image, image_path):
        super().__init__()
        self.model = model
        self.image = image
        self.image_path = image_path

    def run(self):
        try:
            start_time = time.time()

            for i in range(101):
                self.progress_update.emit(i)
                self.msleep(20)

            results = self.model.predict(self.image)
            processing_time = (time.time() - start_time) * 1000

            total_eggs = len(results)
            good_eggs = sum(1 for r in results if r['class'] == 0)
            bad_eggs = total_eggs - good_eggs

            detection_results = {
                "image": self.image,
                "image_path": self.image_path,
                "detections": results,
                "stats": {
                    "total": total_eggs,
                    "good": good_eggs,
                    "bad": bad_eggs,
                    "time": f"{processing_time:.2f}ms",
                    "time_ms_raw": processing_time
                },
                "processing_time": processing_time
            }

            self.finished.emit(detection_results)

        except Exception as e:
            self.error_occurred.emit(f"检测过程中出错: {str(e)}")
            self.finished.emit(None)
