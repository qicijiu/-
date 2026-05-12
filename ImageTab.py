import cv2
import datetime
import time
import numpy as np
import requests
import base64
from ultralytics import YOLO
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QTableWidget, QTableWidgetItem,
    QProgressBar, QDialog, QHeaderView, QLineEdit, QMessageBox, QComboBox,
    QSizePolicy, QScrollArea, QGridLayout, QCheckBox, QFrame, QTextEdit,
    QGroupBox
)
from PySide6.QtGui import (
    QPixmap, QFont, QImage, QPainter, QColor, QCursor, QPen, QIcon
)
from PySide6.QtCore import Qt
from Camera import CameraDialog
from DetectionModel import DetectionModel
from StatsCard import StatsCard
from ZoomableImageLabel import ZoomableImageLabel
from DetectionRenderer import DetectionRenderer
from APIMattingService import ImagePreprocessor, APIMattingService
from ThompsonSampling import DetectionManager


# --------------------------- 自适应图像检测标签页 ---------------------------
class ImageTab(QWidget):
    """优化后的图像检测标签页，包含进度条、统计卡片和交互功能"""

    def __init__(self, sidebar, record_table, announcer, current_user, db_manager, parent=None):
        super().__init__(parent)
        self.sidebar = sidebar
        self.record_table = record_table
        self.announcer = announcer
        self.current_user = current_user
        self.db = db_manager
        self.image_path = None
        self.detection_model = DetectionModel()
        self.detection_renderer = DetectionRenderer()
        self.preprocessor = ImagePreprocessor()
        self.matting_service = APIMattingService()

        # 新增：检测管理器
        self.detection_manager = DetectionManager()

        self.current_detections = []
        self.original_pixmap = None
        self.processed_image = None
        self.preprocessing_enabled = False
        self.use_api_matting = False
        self.temp_image_path = "temp_processed_image.jpg"

        # 检测类别
        self.detection_classes = ['brown-egg', 'white-egg', 'blood-egg', 'broken-egg', 'dirty-egg']

        self.init_ui()

    def init_ui(self):
        """初始化UI组件"""
        # 主布局
        main_layout = QVBoxLayout()
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # 创建滚动区域
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # 内容部件
        content_widget = QWidget()
        self.content_layout = QVBoxLayout(content_widget)
        self.content_layout.setSpacing(20)
        self.content_layout.setContentsMargins(10, 10, 10, 10)

        self.create_header_section()
        self.create_llm_api_section()  # 新增LLM API配置区域
        self.create_api_config_section()
        self.create_preprocessing_section()
        self.create_detection_strategy_section()  # 新增检测策略区域
        self.create_button_section()
        self.create_progress_section()
        self.create_stats_section()
        self.create_image_section()
        self.create_result_section()

        scroll_area.setWidget(content_widget)
        main_layout.addWidget(scroll_area)
        self.setLayout(main_layout)

    def create_llm_api_section(self):
        """创建LLM API配置区域"""
        self.llm_group = QGroupBox("🧠 大模型API配置")
        self.llm_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #1e88e5;
            }
        """)

        llm_layout = QGridLayout()
        llm_layout.setSpacing(10)

        # LLM API密钥输入
        llm_layout.addWidget(QLabel("大模型API密钥:"), 0, 0)
        self.llm_api_key_input = QLineEdit()
        self.llm_api_key_input.setPlaceholderText("输入千问模型API密钥")
        self.llm_api_key_input.setEchoMode(QLineEdit.Password)
        llm_layout.addWidget(self.llm_api_key_input, 0, 1)

        self.configure_llm_btn = QPushButton("配置LLM API")
        self.configure_llm_btn.setStyleSheet(self.get_button_style("#9c27b0", "#7b1fa2"))
        self.configure_llm_btn.clicked.connect(self.configure_llm_api)
        llm_layout.addWidget(self.configure_llm_btn, 0, 2)

        # LLM使用选项
        self.use_llm_detection_cb = QCheckBox("启用大模型融合检测（需要网络，精度更高）")
        self.use_llm_detection_cb.toggled.connect(self.toggle_llm_detection)
        llm_layout.addWidget(self.use_llm_detection_cb, 1, 0, 1, 3)

        self.llm_group.setLayout(llm_layout)
        self.content_layout.addWidget(self.llm_group)

    def create_detection_strategy_section(self):
        """创建检测策略显示区域"""
        self.strategy_group = QGroupBox("🎯 检测策略信息")
        self.strategy_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #1e88e5;
            }
        """)

        strategy_layout = QGridLayout()
        strategy_layout.setSpacing(8)

        # 当前策略显示
        strategy_layout.addWidget(QLabel("当前策略:"), 0, 0)
        self.current_strategy_label = QLabel("未选择")
        self.current_strategy_label.setStyleSheet("color: #1e88e5; font-weight: bold;")
        strategy_layout.addWidget(self.current_strategy_label, 0, 1)

        # Thompson Sampling分数显示
        strategy_layout.addWidget(QLabel("模型分数:"), 1, 0)
        self.thompson_scores_label = QLabel("未计算")
        self.thompson_scores_label.setStyleSheet("color: #666; font-size: 12px;")
        strategy_layout.addWidget(self.thompson_scores_label, 1, 1)

        # 融合权重显示
        strategy_layout.addWidget(QLabel("融合权重:"), 2, 0)
        self.fusion_weights_label = QLabel("YOLO: 0.6, LLM: 0.4")
        self.fusion_weights_label.setStyleSheet("color: #666; font-size: 12px;")
        strategy_layout.addWidget(self.fusion_weights_label, 2, 1)

        # 查看详细统计按钮
        self.view_stats_btn = QPushButton("查看详细统计")
        self.view_stats_btn.setStyleSheet(self.get_button_style("#607d8b", "#455a64"))
        self.view_stats_btn.clicked.connect(self.show_detection_stats)
        strategy_layout.addWidget(self.view_stats_btn, 3, 0, 1, 2)

        self.strategy_group.setLayout(strategy_layout)
        self.content_layout.addWidget(self.strategy_group)

    def configure_llm_api(self):
        """配置LLM API"""
        api_key = self.llm_api_key_input.text().strip()
        if not api_key:
            QMessageBox.warning(self, "警告", "请输入大模型API密钥")
            return

        try:
            self.detection_manager.set_llm_api_key(api_key)
            QMessageBox.information(self, "成功", "LLM API配置成功")
            self.announcer.speak("大模型API配置成功")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"LLM API配置失败: {str(e)}")

    def toggle_llm_detection(self, enabled):
        """切换LLM检测状态"""
        if enabled and not self.llm_api_key_input.text().strip():
            QMessageBox.warning(self, "警告", "请先配置大模型API密钥")
            self.use_llm_detection_cb.setChecked(False)

    def show_detection_stats(self):
        """显示检测统计信息"""
        stats = self.detection_manager.thompson_sampling.get_model_stats()
        weights = self.detection_manager.weight_fusion.model_weights

        stats_text = "📊 检测模型统计信息\n\n"
        stats_text += "Thompson Sampling统计:\n"
        for model, data in stats.items():
            stats_text += f"  {model}:\n"
            stats_text += f"    成功率: {data['success_rate']:.3f}\n"
            stats_text += f"    总次数: {data['total_attempts']}\n"
            stats_text += f"    Beta参数: ({data['beta_params'][0]:.1f}, {data['beta_params'][1]:.1f})\n\n"

        stats_text += "融合权重:\n"
        stats_text += f"  YOLO: {weights['yolo']:.3f}\n"
        stats_text += f"  LLM: {weights['llm']:.3f}"

        QMessageBox.information(self, "检测统计", stats_text)

    def detect_image(self):
        """执行图像检测（支持融合检测）"""
        if not self.image_path:
            QMessageBox.warning(self, "警告", "请先上传图片")
            self.announcer.speak("请先上传图片")
            return

        params = self.sidebar.get_detection_params()
        if not params['weight_path']:
            QMessageBox.warning(self, "警告", "请先上传权重文件")
            self.announcer.speak("请先上传权重文件")
            return

        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_label.setText("正在加载模型...")

        try:
            self.announcer.speak_status("start")
            QApplication.processEvents()

            # 模拟进度更新
            for i in range(101):
                self.progress_bar.setValue(i)
                if i < 20:
                    self.progress_label.setText("正在加载模型...")
                elif i < 50:
                    self.progress_label.setText("正在检测图像...")
                elif i < 80:
                    if self.use_llm_detection_cb.isChecked():
                        self.progress_label.setText("正在调用大模型API...")
                    else:
                        self.progress_label.setText("正在处理检测结果...")
                else:
                    self.progress_label.setText("正在生成结果...")
                QApplication.processEvents()
                time.sleep(0.01)

            # 应用预处理（如果启用）
            detection_image_path = self.image_path
            if self.preprocessing_enabled:
                cv_image = cv2.imread(self.image_path)
                if cv_image is not None:
                    processed_image = self.apply_preprocessing(cv_image)
                    temp_path = self.preprocessor.save_temp_image(processed_image, self.temp_image_path)
                    detection_image_path = temp_path
                    self.processed_image = processed_image

            # 执行检测
            if self.use_llm_detection_cb.isChecked():
                # 使用融合检测
                final_results, strategy, debug_info = self.detection_manager.detect_with_fusion(
                    detection_image_path,
                    self.detection_model.model,
                    self.detection_classes
                )

                # 更新策略信息
                self.current_strategy_label.setText(strategy)
                scores_text = ", ".join([f"{k}: {v:.3f}" for k, v in debug_info['thompson_scores'].items()])
                self.thompson_scores_label.setText(scores_text)

                weights = self.detection_manager.weight_fusion.model_weights
                self.fusion_weights_label.setText(f"YOLO: {weights['yolo']:.2f}, LLM: {weights['llm']:.2f}")

                # 转换结果格式
                detections = self._convert_fusion_to_detection_format(final_results)

            else:
                # 使用传统YOLO检测
                result = self.detection_model.detect_image(detection_image_path, params)
                detections = self._convert_to_detection_format(result)
                strategy = "yolo_only"
                self.current_strategy_label.setText(strategy)

            # 使用DetectionRenderer绘制检测结果
            if self.preprocessing_enabled and self.processed_image is not None:
                height, width = self.processed_image.shape[:2]
                bytes_per_line = 3 * width
                q_image = QImage(self.processed_image.data, width, height, bytes_per_line, QImage.Format_BGR888)
                base_pixmap = QPixmap.fromImage(q_image)
            else:
                base_pixmap = self.original_pixmap

            result_pixmap = self.detection_renderer.draw_detections_on_pixmap(
                base_pixmap, detections
            )

            # 显示结果图像
            self.result_img_label.setPixmap(result_pixmap)

            # 更新结果
            self._update_results_table(detections, strategy)

            # 隐藏进度条
            self.progress_bar.setVisible(False)
            self.progress_label.setText("检测完成")

            self.announcer.speak_status("complete")

        except Exception as e:
            error_msg = f"检测失败: {str(e)}"
            QMessageBox.critical(self, "错误", error_msg)
            self.result_img_label.setText("检测失败")
            self.progress_bar.setVisible(False)
            self.progress_label.setText("检测失败")
            self.announcer.speak_status("error", error_msg)

    def _convert_fusion_to_detection_format(self, fusion_results):
        """将融合结果转换为DetectionRenderer需要的格式"""
        detections = []
        for i, det in enumerate(fusion_results):
            detections.append({
                'bbox': det['bbox'],
                'confidence': det['confidence'],
                'class_name': det['class'],
                'source': det.get('source', 'unknown'),
                'index': i
            })
        return detections

    def _update_results_table(self, detections, strategy):
        """更新结果表格和统计信息"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        total_eggs = len(detections)
        good_eggs = 0
        bad_eggs = 0
        start_time = time.time()

        # 显示结果区域
        self.result_table.setVisible(True)
        self.findChild(QLabel, None).setVisible(True)

        self.result_table.setRowCount(total_eggs)
        self.current_detections = []
        self.result_count_label.setText(f"检测到 {total_eggs} 个鸡蛋 (策略: {strategy})")

        for i, det in enumerate(detections):
            bbox = det['bbox']
            confidence = det['confidence']
            class_name = det['class_name']
            source = det.get('source', 'unknown')

            # 存储检测结果
            self.current_detections.append({
                'bbox': bbox,
                'confidence': confidence,
                'class_name': class_name,
                'source': source,
                'index': i
            })

            # 添加表格项
            self.result_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.result_table.setItem(i, 1, QTableWidgetItem(f"{class_name} ({source})"))
            self.result_table.setItem(i, 2, QTableWidgetItem(f"{confidence:.3f}"))
            self.result_table.setItem(i, 3, QTableWidgetItem(str(bbox)))

            # 设置行颜色
            if class_name in ["brown-egg", "white-egg"]:
                good_eggs += 1
                color = QColor(232, 245, 233)  # 浅绿色
            else:
                bad_eggs += 1
                color = QColor(255, 235, 238)  # 浅红色

            for col in range(4):
                item = self.result_table.item(i, col)
                if item:
                    item.setBackground(color)

            # 记录到历史表
            self._add_to_record_table(
                timestamp, "图片", class_name, confidence, bbox
            )

        # 更新统计卡片
        processing_time = (time.time() - start_time) * 1000
        self.update_stats_cards(total_eggs, good_eggs, bad_eggs, processing_time)

        # 显示统计卡片
        self.stats_container.setVisible(True)

        # 播报检测结果
        self.announcer.speak_detection_result("image_detection", total_eggs=total_eggs,
                                              good_eggs=good_eggs, bad_eggs=bad_eggs)

    def create_api_config_section(self):
        """创建API配置区域"""
        self.api_group = QGroupBox("🔧 API抠图配置")
        self.api_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #1e88e5;
            }
        """)

        api_layout = QGridLayout()
        api_layout.setSpacing(10)

        # API密钥输入
        api_layout.addWidget(QLabel("Remove.bg API密钥:"), 0, 0)
        self.api_key_input = QLineEdit()
        self.api_key_input.setPlaceholderText("输入Remove.bg API密钥")
        self.api_key_input.setEchoMode(QLineEdit.Password)
        api_layout.addWidget(self.api_key_input, 0, 1)

        self.configure_api_btn = QPushButton("配置API")
        self.configure_api_btn.setStyleSheet(self.get_button_style("#9c27b0", "#7b1fa2"))
        self.configure_api_btn.clicked.connect(self.configure_api)
        api_layout.addWidget(self.configure_api_btn, 0, 2)

        # API使用选项
        self.use_api_matting_cb = QCheckBox("使用API抠图（需要网络，效果更好）")
        self.use_api_matting_cb.toggled.connect(self.toggle_api_matting)
        api_layout.addWidget(self.use_api_matting_cb, 1, 0, 1, 3)

        self.api_group.setLayout(api_layout)
        self.content_layout.addWidget(self.api_group)

    def create_preprocessing_section(self):
        """创建图像预处理控制区域"""
        self.preprocess_group = QGroupBox("🛠️ 图像预处理选项")
        self.preprocess_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #1e88e5;
            }
        """)

        preprocess_layout = QGridLayout()
        preprocess_layout.setSpacing(10)

        # 预处理开关
        self.enable_preprocess_cb = QCheckBox("启用图像预处理")
        self.enable_preprocess_cb.toggled.connect(self.toggle_preprocessing)
        preprocess_layout.addWidget(self.enable_preprocess_cb, 0, 0, 1, 2)

        # 背景移除
        self.remove_bg_cb = QCheckBox("背景移除")
        preprocess_layout.addWidget(self.remove_bg_cb, 1, 0)

        # 对比度增强
        self.enhance_contrast_cb = QCheckBox("对比度增强")
        preprocess_layout.addWidget(self.enhance_contrast_cb, 1, 1)

        # 降噪
        self.denoise_cb = QCheckBox("降噪处理")
        preprocess_layout.addWidget(self.denoise_cb, 2, 0)

        # 锐化
        self.sharpen_cb = QCheckBox("图像锐化")
        preprocess_layout.addWidget(self.sharpen_cb, 2, 1)

        # 亮度调整滑块
        brightness_layout = QHBoxLayout()
        brightness_layout.addWidget(QLabel("亮度:"))
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(-100, 100)
        self.brightness_slider.setValue(0)
        self.brightness_label = QLabel("0")
        brightness_layout.addWidget(self.brightness_slider)
        brightness_layout.addWidget(self.brightness_label)
        preprocess_layout.addLayout(brightness_layout, 3, 0, 1, 2)

        # 对比度调整滑块
        contrast_layout = QHBoxLayout()
        contrast_layout.addWidget(QLabel("对比度:"))
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(-100, 100)
        self.contrast_slider.setValue(0)
        self.contrast_label = QLabel("0")
        contrast_layout.addWidget(self.contrast_slider)
        contrast_layout.addWidget(self.contrast_label)
        preprocess_layout.addLayout(contrast_layout, 4, 0, 1, 2)

        # 饱和度调整滑块
        saturation_layout = QHBoxLayout()
        saturation_layout.addWidget(QLabel("饱和度:"))
        self.saturation_slider = QSlider(Qt.Horizontal)
        self.saturation_slider.setRange(0, 200)
        self.saturation_slider.setValue(100)
        self.saturation_label = QLabel("1.0")
        saturation_layout.addWidget(self.saturation_slider)
        saturation_layout.addWidget(self.saturation_label)
        preprocess_layout.addLayout(saturation_layout, 5, 0, 1, 2)

        # 预览预处理按钮
        self.preview_btn = QPushButton("预览预处理效果")
        self.preview_btn.setStyleSheet(self.get_button_style("#9c27b0", "#7b1fa2"))
        self.preview_btn.clicked.connect(self.preview_preprocessing)
        preprocess_layout.addWidget(self.preview_btn, 6, 0, 1, 2)

        self.preprocess_group.setLayout(preprocess_layout)
        self.content_layout.addWidget(self.preprocess_group)

        # 连接滑块信号
        self.brightness_slider.valueChanged.connect(
            lambda v: self.brightness_label.setText(str(v))
        )
        self.contrast_slider.valueChanged.connect(
            lambda v: self.contrast_label.setText(str(v))
        )
        self.saturation_slider.valueChanged.connect(
            lambda v: self.saturation_label.setText(f"{v / 100:.1f}")
        )

        # 初始禁用预处理控件
        self.toggle_preprocessing(False)

    def configure_api(self):
        """配置API"""
        api_key = self.api_key_input.text().strip()
        if not api_key:
            QMessageBox.warning(self, "警告", "请输入API密钥")
            return

        try:
            self.matting_service.set_api_key(api_key)
            QMessageBox.information(self, "成功", "API配置成功")
            self.announcer.speak("API配置成功")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"API配置失败: {str(e)}")

    def toggle_api_matting(self, enabled):
        """切换API抠图状态"""
        self.use_api_matting = enabled
        if enabled and not self.matting_service.is_configured:
            QMessageBox.warning(self, "警告", "请先配置API密钥")
            self.use_api_matting_cb.setChecked(False)

    def toggle_preprocessing(self, enabled):
        """切换预处理控件的启用状态"""
        self.preprocessing_enabled = enabled
        self.remove_bg_cb.setEnabled(enabled)
        self.enhance_contrast_cb.setEnabled(enabled)
        self.denoise_cb.setEnabled(enabled)
        self.sharpen_cb.setEnabled(enabled)
        self.brightness_slider.setEnabled(enabled)
        self.contrast_slider.setEnabled(enabled)
        self.saturation_slider.setEnabled(enabled)
        self.preview_btn.setEnabled(enabled)

    def create_header_section(self):
        """创建标题区域"""
        title = QLabel("🥚蛋无虚发————智能鸡蛋检测系统")
        title.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        title.setStyleSheet("color: #1e88e5; margin-bottom: 10px;")
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel("上传图片进行鸡蛋类型识别和缺陷检测")
        subtitle.setFont(QFont("Microsoft YaHei", 14))
        subtitle.setStyleSheet("color: #666; margin-bottom: 20px;")
        subtitle.setAlignment(Qt.AlignCenter)

        self.content_layout.addWidget(title)
        self.content_layout.addWidget(subtitle)

    def create_button_section(self):
        """创建按钮区域"""
        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)

        buttons = [
            ("📁 上传图片", "#1e88e5", "#1565c0", self.select_image),
            ("📷 摄像头检测", "#42a5f5", "#1e88e5", self.start_camera_detection),
            ("🔍 执行检测", "#2979ff", "#1565c0", self.detect_image),
            ("💾 保存结果", "#4caf50", "#388e3c", self.save_result_image),
            ("🔄 重置视图", "#ff9800", "#f57c00", self.reset_image_views)
        ]

        for text, color1, color2, callback in buttons:
            btn = QPushButton(text)
            btn.setMinimumHeight(45)
            btn.setStyleSheet(self.get_button_style(color1, color2))
            btn.clicked.connect(callback)
            button_layout.addWidget(btn)

        self.content_layout.addLayout(button_layout)

    def create_progress_section(self):
        """创建进度条区域"""
        self.progress_container = QWidget()
        progress_layout = QVBoxLayout(self.progress_container)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #ddd;
                border-radius: 8px;
                text-align: center;
                height: 20px;
                font-size: 12px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #1e88e5, stop:1 #2979ff);
                border-radius: 7px;
            }
        """)

        self.progress_label = QLabel("就绪")
        self.progress_label.setAlignment(Qt.AlignCenter)
        self.progress_label.setStyleSheet("color: #666; font-size: 12px; margin-top: 5px;")

        progress_layout.addWidget(self.progress_bar)
        progress_layout.addWidget(self.progress_label)

        self.content_layout.addWidget(self.progress_container)

    def create_stats_section(self):
        """创建统计卡片区域"""
        self.stats_container = QWidget()
        stats_layout = QHBoxLayout(self.stats_container)
        stats_layout.setSpacing(15)

        # 初始化统计卡片
        self.total_card = StatsCard("总鸡蛋数", "1482", "#1e88e5", "🥚")
        self.good_card = StatsCard("正常鸡蛋", "852", "#4caf50", "✅")
        self.bad_card = StatsCard("异常鸡蛋", "630", "#f44336", "❌")
        self.time_card = StatsCard("检测耗时", "0ms", "#ff9800", "⏱️")

        stats_layout.addWidget(self.total_card)
        stats_layout.addWidget(self.good_card)
        stats_layout.addWidget(self.bad_card)
        stats_layout.addWidget(self.time_card)

        self.content_layout.addWidget(self.stats_container)
        self.stats_container.setVisible(False)

    def create_image_section(self):
        """创建图片显示区域"""
        self.image_container = QWidget()
        image_layout = QHBoxLayout(self.image_container)
        image_layout.setSpacing(20)

        # 使用可缩放的图像标签
        self.original_group = self.create_image_group("原始图片", "img_label")
        self.result_group = self.create_image_group("检测结果", "result_img_label")

        image_layout.addWidget(self.original_group)
        image_layout.addWidget(self.result_group)

        self.content_layout.addWidget(self.image_container)

    def create_image_group(self, title, label_name):
        """创建图片显示组"""
        group = QWidget()
        group.setMinimumSize(400, 300)
        layout = QVBoxLayout(group)
        layout.setSpacing(10)

        title_label = QLabel(title)
        title_label.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #333; margin-bottom: 5px;")

        # 使用可缩放的图像标签
        image_label = ZoomableImageLabel()
        image_label.setMinimumSize(400, 300)
        image_label.setText("请上传图片" if "原始" in title else "等待检测")
        image_label.setStyleSheet("""
            ZoomableImageLabel {
                background: #f8f9fa;
                border: 2px dashed #dee2e6;
                border-radius: 12px;
                color: #6c757d;
                font-size: 16px;
            }
        """)

        layout.addWidget(title_label)
        layout.addWidget(image_label)

        setattr(self, label_name, image_label)
        return group

    def create_result_section(self):
        """创建结果表格区域"""
        # 结果标题
        result_header = QWidget()
        result_header_layout = QHBoxLayout(result_header)

        table_title = QLabel("检测结果详情")
        table_title.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        table_title.setStyleSheet("color: #333;")

        self.result_count_label = QLabel("检测到 0 个鸡蛋")
        self.result_count_label.setFont(QFont("Microsoft YaHei", 12))
        self.result_count_label.setStyleSheet("color: #666;")

        result_header_layout.addWidget(table_title)
        result_header_layout.addStretch()
        result_header_layout.addWidget(self.result_count_label)

        self.content_layout.addWidget(result_header)

        # 结果表格
        self.result_table = QTableWidget(0, 4)  # 改为4列：序号、类别、置信度、位置
        self.result_table.setHorizontalHeaderLabels(["序号", "类别", "置信度", "位置"])

        # 设置表格样式和列宽
        self.result_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #e0e0e0;
                border-radius: 8px;
                background: white;
                gridline-color: #f0f0f0;
                font-size: 12px;
            }
            QTableWidget::item {
                padding: 8px 12px;
                border-bottom: 1px solid #f5f5f5;
            }
            QTableWidget::item:selected {
                background: #e3f2fd;
                color: #1565c0;
            }
            QHeaderView::section {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #1e88e5, stop:1 #1565c0);
                color: white;
                font-weight: bold;
                border: none;
                padding: 12px 8px;
                font-size: 13px;
            }
        """)

        # 设置列宽
        header = self.result_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 序号列自适应
        header.setSectionResizeMode(1, QHeaderView.Stretch)  # 类别列拉伸
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)  # 置信度列自适应
        header.setSectionResizeMode(3, QHeaderView.Stretch)  # 位置列拉伸

        # 设置表格属性
        self.result_table.setAlternatingRowColors(True)
        self.result_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.result_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.result_table.setMinimumHeight(200)
        self.result_table.setMaximumHeight(400)

        # 连接行选择信号
        self.result_table.itemSelectionChanged.connect(self.on_table_selection_changed)

        self.content_layout.addWidget(self.result_table)

        # 初始隐藏结果区域
        self.result_table.setVisible(False)
        result_header.setVisible(False)

    def get_button_style(self, color1, color2):
        return f"""
            QPushButton {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {color1}, stop:1 {color2});
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 5px;
                font-weight: bold;
                font-size: 14px;
                min-height: 45px;
            }}
            QPushButton:hover {{
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 {color1}, stop:0.8 {color2});
            }}
            QPushButton:pressed {{
                background: {color2};
            }}
            QPushButton:disabled {{
                background: #ccc;
                color: #666;
            }}
        """

    def select_image(self):
        """选择并显示图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_path:
            self.image_path = file_path
            self.display_image(file_path, self.img_label)
            self.announcer.speak("图片上传成功")

            # 重置状态
            self.reset_detection_state()

    def display_image(self, file_path, label):
        """显示图片到指定标签"""
        pixmap = QPixmap(file_path)
        self.original_pixmap = pixmap  # 保存原始图像
        label.setPixmap(pixmap)

    def apply_preprocessing(self, image):
        """应用图像预处理"""
        if not self.preprocessing_enabled:
            return image

        processed = image.copy()

        # 背景移除 - 支持API和本地两种方式
        if self.remove_bg_cb.isChecked():
            if self.use_api_matting and self.image_path:
                try:
                    # 使用API抠图
                    processed = self.matting_service.remove_background_api(self.image_path)
                    # 如果返回的是RGBA图像，转换为BGR
                    if processed.shape[2] == 4:
                        processed = cv2.cvtColor(processed, cv2.COLOR_BGRA2BGR)
                except Exception as e:
                    QMessageBox.warning(self, "API抠图失败", f"将使用本地算法: {str(e)}")
                    processed, _ = self.preprocessor.remove_background(processed)
            else:
                # 使用本地算法
                processed, _ = self.preprocessor.remove_background(processed)

        # 亮度和对比度调整
        brightness = self.brightness_slider.value()
        contrast = self.contrast_slider.value()
        processed = self.preprocessor.adjust_brightness_contrast(processed, brightness, contrast)

        # 饱和度调整
        saturation = self.saturation_slider.value() / 100.0
        processed = self.preprocessor.adjust_saturation(processed, saturation)

        # 对比度增强
        if self.enhance_contrast_cb.isChecked():
            processed = self.preprocessor.enhance_contrast_clahe(processed)

        # 降噪处理
        if self.denoise_cb.isChecked():
            processed = self.preprocessor.remove_noise_bilateral(processed)

        # 图像锐化
        if self.sharpen_cb.isChecked():
            processed = self.preprocessor.apply_sharpen(processed)

        return processed

    def preview_preprocessing(self):
        """预览预处理效果"""
        if not self.image_path:
            QMessageBox.warning(self, "警告", "请先上传图片")
            return

        # 读取图像
        cv_image = cv2.imread(self.image_path)
        if cv_image is None:
            QMessageBox.warning(self, "警告", "无法读取图片")
            return

        # 应用预处理
        processed_image = self.apply_preprocessing(cv_image)

        # 转换为QPixmap并显示
        height, width = processed_image.shape[:2]
        bytes_per_line = 3 * width
        q_image = QImage(processed_image.data, width, height, bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(q_image)

        self.result_img_label.setPixmap(pixmap)
        self.announcer.speak("预处理预览完成")

    def detect_image(self):
        """执行图像检测"""
        if not self.image_path:
            QMessageBox.warning(self, "警告", "请先上传图片")
            self.announcer.speak("请先上传图片")
            return

        params = self.sidebar.get_detection_params()
        if not params['weight_path']:
            QMessageBox.warning(self, "警告", "请先上传权重文件")
            self.announcer.speak("请先上传权重文件")
            return

        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_label.setText("正在加载模型...")

        try:
            self.announcer.speak_status("start")
            QApplication.processEvents()

            # 模拟进度更新
            for i in range(101):
                self.progress_bar.setValue(i)
                if i < 30:
                    self.progress_label.setText("正在加载模型...")
                elif i < 70:
                    self.progress_label.setText("正在检测图像...")
                else:
                    self.progress_label.setText("正在生成结果...")
                QApplication.processEvents()
                time.sleep(0.01)  # 模拟处理时间

            # 应用预处理（如果启用）
            detection_image_path = self.image_path
            if self.preprocessing_enabled:
                cv_image = cv2.imread(self.image_path)
                if cv_image is not None:
                    processed_image = self.apply_preprocessing(cv_image)
                    # 保存处理后的图像到临时文件
                    temp_path = self.preprocessor.save_temp_image(processed_image, self.temp_image_path)
                    detection_image_path = temp_path
                    self.processed_image = processed_image

            # 实际检测 - 使用正确的图像路径
            result = self.detection_model.detect_image(detection_image_path, params)

            # 使用DetectionRenderer绘制检测结果
            detections = self._convert_to_detection_format(result)

            # 使用原始图像或预处理后的图像作为基础
            if self.preprocessing_enabled and self.processed_image is not None:
                # 将处理后的图像转换为QPixmap
                height, width = self.processed_image.shape[:2]
                bytes_per_line = 3 * width
                q_image = QImage(self.processed_image.data, width, height, bytes_per_line, QImage.Format_BGR888)
                base_pixmap = QPixmap.fromImage(q_image)
            else:
                base_pixmap = self.original_pixmap

            result_pixmap = self.detection_renderer.draw_detections_on_pixmap(
                base_pixmap, detections
            )

            # 显示结果图像
            self.result_img_label.setPixmap(result_pixmap)

            # 更新结果
            self._update_results_table(result)

            # 隐藏进度条
            self.progress_bar.setVisible(False)
            self.progress_label.setText("检测完成")

            self.announcer.speak_status("complete")

        except Exception as e:
            error_msg = f"检测失败: {str(e)}"
            QMessageBox.critical(self, "错误", error_msg)
            self.result_img_label.setText("检测失败")
            self.progress_bar.setVisible(False)
            self.progress_label.setText("检测失败")
            self.announcer.speak_status("error", error_msg)

    def _convert_to_detection_format(self, result):
        """将YOLO结果转换为DetectionRenderer需要的格式"""
        detections = []
        boxes = result.boxes
        names = self.detection_model.model.names

        for det in boxes:
            x1, y1, x2, y2 = map(int, det.xyxy[0].cpu().numpy())
            confidence = float(det.conf[0])
            cls = int(det.cls[0])

            class_name = names[cls]

            detections.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': confidence,
                'class_name': class_name
            })

        return detections

    def _update_results_table(self, result):
        """更新结果表格和统计信息"""
        boxes = result.boxes
        names = self.detection_model.model.names
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        total_eggs = len(boxes)
        good_eggs = 0
        bad_eggs = 0
        start_time = time.time()

        # 显示结果区域
        self.result_table.setVisible(True)
        self.findChild(QLabel, None).setVisible(True)  # 显示结果标题

        self.result_table.setRowCount(total_eggs)
        self.current_detections = []  # 清空之前的检测结果
        self.result_count_label.setText(f"检测到 {total_eggs} 个鸡蛋")

        for i, det in enumerate(boxes):
            x1, y1, x2, y2 = map(int, det.xyxy[0].cpu().numpy())
            confidence = float(det.conf[0])
            cls = int(det.cls[0])

            class_name = names[cls]

            # 存储检测结果用于交互 - 使用DetectionRenderer期望的格式
            self.current_detections.append({
                'bbox': [x1, y1, x2, y2],
                'confidence': confidence,
                'class_name': class_name,  # 确保包含class_name
                'class': class_name,  # 保持向后兼容
                'index': i
            })

            # 添加表格项
            self.result_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))  # 序号
            self.result_table.setItem(i, 1, QTableWidgetItem(class_name))
            self.result_table.setItem(i, 2, QTableWidgetItem(f"{confidence:.3f}"))
            self.result_table.setItem(i, 3, QTableWidgetItem(f"[{x1},{y1},{x2},{y2}]"))

            # 设置行颜色
            if class_name in ["brown-egg", "white-egg"]:
                good_eggs += 1
                color = QColor(232, 245, 233)  # 浅绿色
            else:
                bad_eggs += 1
                color = QColor(255, 235, 238)  # 浅红色

            for col in range(4):
                item = self.result_table.item(i, col)
                if item:
                    item.setBackground(color)

            # 记录到历史表
            self._add_to_record_table(
                timestamp, "图片", class_name, confidence, [x1, y1, x2, y2]
            )

        # 更新统计卡片
        processing_time = (time.time() - start_time) * 1000
        self.update_stats_cards(total_eggs, good_eggs, bad_eggs, processing_time)

        # 显示统计卡片
        self.stats_container.setVisible(True)

        # 播报检测结果
        self.announcer.speak_detection_result("image_detection", total_eggs=total_eggs,
                                              good_eggs=good_eggs, bad_eggs=bad_eggs)

    def update_stats_cards(self, total, good, bad, processing_time):
        """更新统计卡片"""
        # 更新卡片值
        self.total_card.update_value(str(total))
        self.good_card.update_value(str(good))
        self.bad_card.update_value(str(bad))
        self.time_card.update_value(f"{processing_time:.1f}ms")

    def on_table_selection_changed(self):
        """表格行选择变化事件"""
        selected_items = self.result_table.selectedItems()
        if not selected_items or not self.current_detections:
            return

        # 获取选中的行
        row = selected_items[0].row()
        if row < len(self.current_detections):
            detection = self.current_detections[row]
            self.highlight_detection(detection)

    def highlight_detection(self, detection):
        """在结果图像中高亮显示选中的检测框"""
        if not self.original_pixmap:
            return

        # 确保检测结果包含DetectionRenderer需要的字段
        formatted_detection = {
            'bbox': detection['bbox'],
            'confidence': detection['confidence'],
            'class_name': detection.get('class_name', detection.get('class', 'unknown'))
        }

        # 使用DetectionRenderer绘制高亮效果
        highlighted_detections = [formatted_detection]  # 只高亮选中的检测框

        # 创建基础图像（使用预处理后的图像或原始图像）
        if self.preprocessing_enabled and self.processed_image is not None:
            height, width = self.processed_image.shape[:2]
            bytes_per_line = 3 * width
            q_image = QImage(self.processed_image.data, width, height, bytes_per_line, QImage.Format_BGR888)
            base_pixmap = QPixmap.fromImage(q_image)
        else:
            base_pixmap = self.original_pixmap

        # 创建高亮图像
        highlighted_pixmap = self.detection_renderer.draw_detections_on_pixmap(
            base_pixmap, highlighted_detections
        )

        # 在现有检测结果的基础上添加高亮
        painter = QPainter(highlighted_pixmap)

        # 设置高亮画笔（橙色，更粗的边框）
        pen = QPen(QColor(255, 165, 0))  # 橙色
        pen.setWidth(4)
        painter.setPen(pen)

        # 绘制高亮框
        bbox = detection['bbox']
        painter.drawRect(bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1])

        painter.end()

        # 显示高亮图像
        self.result_img_label.setPixmap(highlighted_pixmap)

    def save_result_image(self):
        """保存结果图像"""
        if not self.result_img_label.pixmap():
            QMessageBox.warning(self, "警告", "没有可保存的结果图像")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存结果图像",
            f"detection_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            "图片文件 (*.png *.jpg *.jpeg)"
        )

        if file_path:
            self.result_img_label.pixmap().save(file_path)
            QMessageBox.information(self, "成功", f"结果图像已保存到: {file_path}")

    def reset_image_views(self):
        """重置图像视图"""
        self.img_label.reset_view()
        self.result_img_label.reset_view()

    def reset_detection_state(self):
        """重置检测状态"""
        self.stats_container.setVisible(False)
        self.result_table.setVisible(False)
        self.findChild(QLabel, None).setVisible(False)  # 隐藏结果标题
        self.result_table.setRowCount(0)
        self.result_img_label.setText("等待检测")
        self.current_detections = []
        # 重置结果图像为原始图像
        if self.original_pixmap:
            self.result_img_label.setPixmap(self.original_pixmap)

    def start_camera_detection(self):
        """启动摄像头检测"""
        params = self.sidebar.get_detection_params()
        if not params['weight_path']:
            QMessageBox.warning(self, "警告", "请先上传权重文件")
            self.announcer.speak("请先上传权重文件")
            return

        if not self.detection_model.load_model(params['weight_path']):
            return

        dlg = CameraDialog(self.detection_model.model, params, self.record_table, self.announcer)
        dlg.exec()

    def _add_to_record_table(self, timestamp, source, cls, confidence, bbox):
        """添加记录到主记录表"""
        row = self.record_table.rowCount()
        self.record_table.insertRow(row)
        self.record_table.setItem(row, 0, QTableWidgetItem(timestamp))
        self.record_table.setItem(row, 1, QTableWidgetItem(source))
        self.record_table.setItem(row, 2, QTableWidgetItem(cls))
        self.record_table.setItem(row, 3, QTableWidgetItem(f"{confidence:.3f}"))
        self.record_table.setItem(row, 4, QTableWidgetItem(str(bbox)))