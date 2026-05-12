import datetime
import os
import tempfile
import re
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import numpy as np
from ultralytics import YOLO
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QTableWidget, QTableWidgetItem,
    QProgressBar, QDialog, QHeaderView, QLineEdit, QMessageBox, QComboBox,
    QSizePolicy, QScrollArea, QGridLayout, QCheckBox, QFrame, QTextEdit,
    QGroupBox, QFormLayout, QDialogButtonBox, QScrollBar
)
from PySide6.QtGui import (
    QPixmap, QFont, QImage, QPainter, QColor, QCursor, QPen, QIcon
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QSize, QTimer, QPoint, QSettings, QPropertyAnimation,
    QEasingCurve, QRect
)
from QwenEggTypeModel import QwenEggTypeModel
from QwenRecognitionThread import QwenRecognitionThread
from ZoomableImageLabel import ZoomableImageLabel
from chat import ApiConfigManager
from ScrollableImageLabel import ScrollableImageLabel


class ApiConfigDialog(QDialog):
    """API配置对话框"""

    def __init__(self, parent=None, current_config=None):
        super().__init__(parent)
        self.config_manager = ApiConfigManager()
        self.current_config = current_config or self.config_manager.load_config()
        self.setWindowTitle("API配置")
        self.setFixedSize(500, 400)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        # API提供商选择
        provider_group = QGroupBox("API提供商")
        provider_layout = QFormLayout(provider_group)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems([
            "Qwen-VL-Plus (默认)",
            "OpenAI",
            "自定义API"
        ])
        self.provider_combo.currentTextChanged.connect(self.on_provider_changed)
        provider_layout.addRow("选择提供商:", self.provider_combo)

        # API配置
        config_group = QGroupBox("API配置")
        config_layout = QFormLayout(config_group)

        self.api_key_input = QLineEdit()
        self.api_key_input.setPlaceholderText("请输入API密钥")
        config_layout.addRow("API密钥:", self.api_key_input)

        self.base_url_input = QLineEdit()
        self.base_url_input.setPlaceholderText("请输入API基础URL")
        config_layout.addRow("基础URL:", self.base_url_input)

        self.model_input = QLineEdit()
        self.model_input.setPlaceholderText("请输入模型名称")
        config_layout.addRow("模型名称:", self.model_input)

        # 高级配置
        advanced_group = QGroupBox("高级配置")
        advanced_layout = QFormLayout(advanced_group)

        self.timeout_input = QLineEdit()
        self.timeout_input.setPlaceholderText("请求超时时间(秒)")
        advanced_layout.addRow("超时时间:", self.timeout_input)

        self.max_tokens_input = QLineEdit()
        self.max_tokens_input.setPlaceholderText("最大token数")
        advanced_layout.addRow("最大token:", self.max_tokens_input)

        # 按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        layout.addWidget(provider_group)
        layout.addWidget(config_group)
        layout.addWidget(advanced_group)
        layout.addWidget(button_box)

        self.setLayout(layout)
        self.load_current_config()

    def on_provider_changed(self, provider):
        """根据选择的提供商自动填充配置"""
        presets = {
            "Qwen-VL-Plus (默认)": {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                "model": "qwen-vl-plus",
                "timeout": 30,
                "max_tokens": 500
            },
            "OpenAI": {
                "base_url": "https://api.openai.com/v1/chat/completions",
                "model": "gpt-4-vision-preview",
                "timeout": 30,
                "max_tokens": 500
            },
            "自定义API": {
                "base_url": "",
                "model": "",
                "timeout": 30,
                "max_tokens": 500
            }
        }

        preset = presets.get(provider, {})
        self.base_url_input.setText(preset.get("base_url", ""))
        self.model_input.setText(preset.get("model", ""))
        self.timeout_input.setText(str(preset.get("timeout", 30)))
        self.max_tokens_input.setText(str(preset.get("max_tokens", 500)))

    def load_current_config(self):
        """加载当前配置"""
        if self.current_config:
            provider = self.current_config.get('provider', 'Qwen-VL-Plus (默认)')
            self.provider_combo.setCurrentText(provider)
            self.api_key_input.setText(self.current_config.get('api_key', ''))
            self.base_url_input.setText(self.current_config.get('base_url', ''))
            self.model_input.setText(self.current_config.get('model', ''))
            self.timeout_input.setText(str(self.current_config.get('timeout', 30)))
            self.max_tokens_input.setText(str(self.current_config.get('max_tokens', 500)))

    def get_config(self):
        """获取配置"""
        return {
            'provider': self.provider_combo.currentText(),
            'api_key': self.api_key_input.text().strip(),
            'base_url': self.base_url_input.text().strip(),
            'model': self.model_input.text().strip(),
            'timeout': int(self.timeout_input.text() or 30),
            'max_tokens': int(self.max_tokens_input.text() or 500)
        }

    def accept(self):
        """验证并接受配置"""
        config = self.get_config()

        if not config['api_key']:
            QMessageBox.warning(self, "警告", "请输入API密钥")
            return

        if not config['base_url']:
            QMessageBox.warning(self, "警告", "请输入基础URL")
            return

        # 保存配置到JSON文件
        if self.config_manager.save_config(config):
            self.current_config = config
            super().accept()
        else:
            QMessageBox.critical(self, "错误", "保存配置失败")


class ImageProcessingThread(QThread):
    """图像处理线程"""

    finished = Signal(dict)  # 处理完成信号
    error_occurred = Signal(str)  # 错误信号
    progress_updated = Signal(int, str)  # 进度更新信号

    def __init__(self, image_path, qwen_model, processing_instruction):
        super().__init__()
        self.image_path = image_path
        self.qwen_model = qwen_model
        self.processing_instruction = processing_instruction
        self.processed_image_path = None

    def run(self):
        """执行图像处理"""
        try:
            # 更新进度：开始处理
            self.progress_updated.emit(10, "正在初始化处理...")

            # 首先进行实际的图像处理
            self.progress_updated.emit(30, "正在执行图像处理...")
            processed_image = self.process_image_locally()

            if processed_image:
                # 保存处理后的图像到临时文件
                self.progress_updated.emit(50, "正在保存处理结果...")
                self.processed_image_path = self.save_processed_image(processed_image)

                # 然后调用API进行分析
                self.progress_updated.emit(70, "正在调用API进行分析...")
                prompt = self._build_processing_prompt()
                api_result = self.qwen_model.process_image_with_instruction(
                    self.processed_image_path,
                    prompt
                )

                # 更新进度：处理完成
                self.progress_updated.emit(90, "正在整合结果...")

                # 整合结果
                result = {
                    'processed_image_path': self.processed_image_path,
                    'processing_description': f"已成功执行 {self.processing_instruction} 处理",
                    'raw_result': api_result.get('raw_result', '') if api_result else '处理完成但API分析失败',
                    'type': api_result.get('type', 'unknown') if api_result else 'unknown',
                    'is_normal': api_result.get('is_normal', False) if api_result else False
                }

                self.progress_updated.emit(100, "处理完成")
                self.finished.emit(result)
            else:
                self.error_occurred.emit("图像处理失败")

        except Exception as e:
            self.error_occurred.emit(str(e))

    def process_image_locally(self):
        """本地图像处理"""
        try:
            # 使用PIL打开图像
            image = Image.open(self.image_path)

            # 根据处理指令执行相应的处理
            if self.processing_instruction == "背景移除":
                processed_image = self.remove_background(image)
            elif self.processing_instruction == "增强对比度":
                processed_image = self.enhance_contrast(image)
            elif self.processing_instruction == "调整亮度":
                processed_image = self.adjust_brightness(image)
            elif self.processing_instruction == "色彩增强":
                processed_image = self.enhance_color(image)
            elif self.processing_instruction == "锐化处理":
                processed_image = self.sharpen_image(image)
            elif self.processing_instruction == "降噪处理":
                processed_image = self.denoise_image(image)
            elif self.processing_instruction == "黑白效果":
                processed_image = self.grayscale_image(image)
            elif self.processing_instruction == "复古效果":
                processed_image = self.vintage_effect(image)
            elif self.processing_instruction == "细节增强":
                processed_image = self.enhance_details(image)
            elif self.processing_instruction == "自动优化":
                processed_image = self.auto_optimize(image)
            else:
                # 默认处理：自动优化
                processed_image = self.auto_optimize(image)

            return processed_image

        except Exception as e:
            print(f"图像处理错误: {e}")
            return None

    def remove_background(self, image):
        """移除背景 - 使用简单的颜色阈值方法"""
        # 将PIL图像转换为OpenCV格式
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # 转换为HSV颜色空间
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # 定义白色和浅色背景的范围
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])

        # 创建掩码
        mask = cv2.inRange(hsv, lower_white, upper_white)

        # 反转掩码以保留鸡蛋区域
        mask = cv2.bitwise_not(mask)

        # 应用形态学操作去除噪声
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 应用掩码
        result = cv2.bitwise_and(cv_image, cv_image, mask=mask)

        # 创建透明背景
        b, g, r = cv2.split(result)
        alpha = mask
        rgba = [b, g, r, alpha]
        transparent_result = cv2.merge(rgba, 4)

        # 转换回PIL格式
        return Image.fromarray(cv2.cvtColor(transparent_result, cv2.COLOR_BGRA2RGBA))

    def enhance_contrast(self, image):
        """增强对比度"""
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(1.5)  # 增强50%

    def adjust_brightness(self, image):
        """调整亮度"""
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(1.2)  # 增强20%

    def enhance_color(self, image):
        """增强色彩"""
        enhancer = ImageEnhance.Color(image)
        return enhancer.enhance(1.3)  # 增强30%

    def sharpen_image(self, image):
        """锐化图像"""
        enhancer = ImageEnhance.Sharpness(image)
        return enhancer.enhance(2.0)  # 增强100%

    def denoise_image(self, image):
        """降噪处理"""
        # 将PIL图像转换为OpenCV格式
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        # 使用中值滤波降噪
        denoised = cv2.medianBlur(cv_image, 5)
        # 转换回PIL格式
        return Image.fromarray(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))

    def grayscale_image(self, image):
        """黑白效果"""
        return image.convert('L').convert('RGB')

    def vintage_effect(self, image):
        """复古效果"""
        # 增加棕褐色调
        result = image.copy()
        # 应用棕褐色滤镜
        r, g, b = result.split()
        r = r.point(lambda i: i * 1.1)  # 增强红色
        g = g.point(lambda i: i * 0.9)  # 减少绿色
        b = b.point(lambda i: i * 0.8)  # 减少蓝色
        return Image.merge('RGB', (r, g, b))

    def enhance_details(self, image):
        """细节增强"""
        # 先锐化
        sharpened = image.filter(ImageFilter.SHARPEN)
        # 再增强对比度
        enhancer = ImageEnhance.Contrast(sharpened)
        return enhancer.enhance(1.2)

    def auto_optimize(self, image):
        """自动优化"""
        # 自动调整对比度、亮度和锐度
        contrast_enhancer = ImageEnhance.Contrast(image)
        image = contrast_enhancer.enhance(1.3)

        brightness_enhancer = ImageEnhance.Brightness(image)
        image = brightness_enhancer.enhance(1.1)

        sharpness_enhancer = ImageEnhance.Sharpness(image)
        image = sharpness_enhancer.enhance(1.2)

        return image

    def save_processed_image(self, image):
        """保存处理后的图像到临时文件"""
        try:
            # 创建临时文件
            temp_dir = tempfile.gettempdir()
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"processed_egg_{timestamp}.png"
            temp_path = os.path.join(temp_dir, filename)

            # 保存图像
            image.save(temp_path, "PNG")
            return temp_path

        except Exception as e:
            print(f"保存处理图像失败: {e}")
            return None

    def _build_processing_prompt(self):
        """根据处理指令构建提示词"""
        base_prompt = "请分析这张经过处理的鸡蛋图片，并按照以下要求进行分析："

        processing_prompts = {
            "背景移除": "图片背景已被移除，请专注于分析鸡蛋主体的特征",
            "增强对比度": "图片对比度已增强，请分析鸡蛋表面特征的清晰度",
            "调整亮度": "图片亮度已调整，请分析鸡蛋颜色和纹理的可见度",
            "色彩增强": "图片色彩已增强，请分析鸡蛋的颜色特征",
            "锐化处理": "图片已锐化处理，请分析鸡蛋边缘和表面纹理的清晰度",
            "降噪处理": "图片已降噪处理，请分析鸡蛋表面的洁净度",
            "黑白效果": "图片已转换为黑白，请分析鸡蛋的纹理特征",
            "复古效果": "图片已添加复古效果，请分析鸡蛋的整体外观",
            "细节增强": "图片细节已增强，请分析鸡蛋表面的微小特征",
            "自动优化": "图片已自动优化，请综合分析鸡蛋的各项特征"
        }

        instruction_text = processing_prompts.get(
            self.processing_instruction,
            "图片已进行处理，请分析鸡蛋的特征"
        )

        # 在处理后也要求进行类型分析
        analysis_prompt = """

请分析鸡蛋的类型和状态：
- 鸡蛋颜色：棕色或白色
- 表面状态：完整、裂纹或污渍
- 类型判断：brown-egg, brown-egg-crack, brown-egg-dirty, white-egg, white-egg-crack, 或 white-egg-dirty

请提供详细的分析理由。
"""

        return f"{base_prompt}\n\n{instruction_text}{analysis_prompt}"


class APITab(QWidget):
    """自适应API调用标签页 - 支持滚动"""

    def __init__(self, sidebar, record_table, announcer, current_user, db_manager, parent=None):
        super().__init__(parent)
        self.sidebar = sidebar
        self.record_table = record_table
        self.announcer = announcer
        self.current_user = current_user
        self.db = db_manager
        self.image_path = None
        self.config_manager = ApiConfigManager()
        self.qwen_model = QwenEggTypeModel()  # 初始化Qwen模型
        self.processed_image_path = None  # 处理后的图像路径

        # 鸡蛋类型映射 - 修复映射关系
        self.egg_type_mapping = {
            'brown-egg': '棕色鸡蛋',
            'brown-egg-crack': '棕色裂纹鸡蛋',
            'brown-egg-dirty': '棕色污渍鸡蛋',
            'white-egg': '白色鸡蛋',
            'white-egg-crack': '白色裂纹鸡蛋',
            'white-egg-dirty': '白色污渍鸡蛋',
            'unknown': '未知类型'
        }

        # 正常状态映射
        self.normal_types = ['brown-egg', 'white-egg']

        self.init_ui()

    def init_ui(self):
        """初始化UI - 使用滚动布局"""
        # 创建主滚动区域
        main_scroll = QScrollArea()
        main_scroll.setWidgetResizable(True)
        main_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        main_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        main_scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background: #f5f7fa;
            }
            QScrollBar:vertical {
                background: #e1e5e9;
                width: 15px;
                margin: 0px;
                border-radius: 7px;
            }
            QScrollBar::handle:vertical {
                background: #a0a7b0;
                border-radius: 7px;
                min-height: 30px;
            }
            QScrollBar::handle:vertical:hover {
                background: #899099;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
            }
            QScrollBar:horizontal {
                height: 0px;
            }
        """)

        # 创建主内容部件
        main_content = QWidget()
        main_layout = QVBoxLayout(main_content)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # 标题区域
        self.create_title_section(main_layout)

        # API配置区域
        self.create_api_config_section(main_layout)

        # 创建左右分栏布局
        content_layout = QHBoxLayout()
        content_layout.setSpacing(20)

        # 左侧：图片操作区域
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(15)

        # 按钮区域
        self.create_button_section(left_layout)

        # 图像处理选项区域
        self.create_processing_section(left_layout)

        # 图像处理进度条区域
        self.create_processing_progress_section(left_layout)

        # 图片显示区域
        self.create_image_display_section(left_layout)

        # 右侧：分析结果区域
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(15)

        # AI分析摘要区域
        self.create_summary_section(right_layout)

        # 完整分析报告区域
        self.create_report_section(right_layout)

        # 添加到主布局
        content_layout.addWidget(left_widget, 1)
        content_layout.addWidget(right_widget, 1)
        main_layout.addLayout(content_layout)

        # 设置滚动区域的内容
        main_scroll.setWidget(main_content)

        # 设置主布局
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(main_scroll)

        # 初始化API状态显示
        self.update_api_status()

    def create_title_section(self, layout):
        """创建标题区域"""
        title = QLabel("🌐 API图像处理与识别")
        title.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        title.setStyleSheet("color: #1e88e5; margin-bottom: 10px;")
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel("使用大模型进行图像处理和鸡蛋类型识别")
        subtitle.setFont(QFont("Microsoft YaHei", 14))
        subtitle.setStyleSheet("color: #666; margin-bottom: 20px;")
        subtitle.setAlignment(Qt.AlignCenter)

        layout.addWidget(title)
        layout.addWidget(subtitle)

    def create_api_config_section(self, layout):
        """创建API配置区域"""
        api_config_layout = QHBoxLayout()

        self.api_status_label = QLabel("🔴 未配置API")
        self.api_status_label.setFont(QFont("Microsoft YaHei", 10))
        self.api_status_label.setStyleSheet("""
            QLabel {
                background: #fff3cd;
                border: 1px solid #ffeaa7;
                border-radius: 6px;
                padding: 8px 12px;
                color: #856404;
            }
        """)

        config_btn = QPushButton("⚙️ 配置API")
        config_btn.setMinimumHeight(35)
        config_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #6c757d, stop:1 #495057);
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
                font-size: 12px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5a6268, stop:1 #495057);
            }
        """)
        config_btn.clicked.connect(self.configure_api)

        api_config_layout.addWidget(self.api_status_label)
        api_config_layout.addWidget(config_btn)
        api_config_layout.addStretch()

        layout.addLayout(api_config_layout)

    def create_button_section(self, layout):
        """创建按钮区域"""
        button_layout = QHBoxLayout()
        button_layout.setSpacing(15)

        upload_btn = QPushButton("📁 上传图片")
        upload_btn.setMinimumHeight(50)
        upload_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #1e88e5, stop:1 #1565c0);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 20px;
                font-weight: bold;
                font-size: 14px;
                min-height: 50px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #42a5f5, stop:1 #1e88e5);
            }
        """)
        upload_btn.clicked.connect(self.select_image)

        detect_btn = QPushButton("🔍 API识别")
        detect_btn.setMinimumHeight(50)
        detect_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4caf50, stop:1 #388e3c);
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px 20px;
                font-weight: bold;
                font-size: 14px;
                min-height: 50px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #66bb6a, stop:1 #4caf50);
            }
        """)
        detect_btn.clicked.connect(self.detect_with_api)

        button_layout.addWidget(upload_btn)
        button_layout.addWidget(detect_btn)
        layout.addLayout(button_layout)

    def create_processing_section(self, layout):
        """创建图像处理选项区域"""
        processing_group = QGroupBox("🛠️ 图像处理选项")
        processing_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #e0e0e0;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #1e88e5;
            }
        """)

        processing_layout = QVBoxLayout(processing_group)

        # 处理指令选择
        instruction_layout = QHBoxLayout()
        instruction_layout.addWidget(QLabel("处理指令:"))

        self.processing_combo = QComboBox()
        self.processing_combo.addItems([
            "背景移除",
            "增强对比度",
            "调整亮度",
            "色彩增强",
            "锐化处理",
            "降噪处理",
            "黑白效果",
            "复古效果",
            "细节增强",
            "自动优化"
        ])
        instruction_layout.addWidget(self.processing_combo)

        # 自定义指令输入
        self.custom_instruction_input = QLineEdit()
        self.custom_instruction_input.setPlaceholderText("或输入自定义处理指令...")
        instruction_layout.addWidget(self.custom_instruction_input)

        processing_layout.addLayout(instruction_layout)

        # 处理按钮
        button_layout = QHBoxLayout()

        self.process_btn = QPushButton("🔄 执行图像处理")
        self.process_btn.setMinimumHeight(40)
        self.process_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #9c27b0, stop:1 #7b1fa2);
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ab47bc, stop:1 #8e24aa);
            }
            QPushButton:disabled {
                background: #ccc;
                color: #666;
            }
        """)
        self.process_btn.clicked.connect(self.process_image)

        self.reset_btn = QPushButton("🔄 重置图像")
        self.reset_btn.setMinimumHeight(40)
        self.reset_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ff9800, stop:1 #f57c00);
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ffa726, stop:1 #ff9800);
            }
        """)
        self.reset_btn.clicked.connect(self.reset_image)

        button_layout.addWidget(self.process_btn)
        button_layout.addWidget(self.reset_btn)

        processing_layout.addLayout(button_layout)
        layout.addWidget(processing_group)

    def create_processing_progress_section(self, layout):
        """创建图像处理进度条区域"""
        progress_group = QGroupBox("📊 处理进度")
        progress_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #607d8b;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #37474f;
            }
        """)

        progress_layout = QVBoxLayout(progress_group)

        # 处理进度条
        self.processing_progress_bar = QProgressBar()
        self.processing_progress_bar.setMinimum(0)
        self.processing_progress_bar.setMaximum(100)
        self.processing_progress_bar.setVisible(False)
        self.processing_progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #b0bec5;
                border-radius: 6px;
                text-align: center;
                height: 25px;
                font-size: 12px;
                background: #f5f5f5;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #9c27b0, stop:1 #7b1fa2);
                border-radius: 5px;
            }
        """)

        # 处理进度标签
        self.processing_progress_label = QLabel("就绪")
        self.processing_progress_label.setAlignment(Qt.AlignCenter)
        self.processing_progress_label.setStyleSheet("""
            color: #546e7a; 
            font-size: 13px; 
            font-weight: bold;
            padding: 5px;
        """)

        # 处理时间标签
        self.processing_time_label = QLabel("")
        self.processing_time_label.setAlignment(Qt.AlignCenter)
        self.processing_time_label.setStyleSheet("color: #78909c; font-size: 11px;")
        self.processing_time_label.setVisible(False)

        progress_layout.addWidget(self.processing_progress_bar)
        progress_layout.addWidget(self.processing_progress_label)
        progress_layout.addWidget(self.processing_time_label)

        layout.addWidget(progress_group)

    def create_image_display_section(self, layout):
        """创建图片显示区域"""
        image_display_layout = QHBoxLayout()

        # 原始图像显示区域
        original_image_group = QGroupBox("📷 原始图像")
        original_image_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #4caf50;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: #e8f5e8;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #2e7d32;
            }
        """)
        original_image_layout = QVBoxLayout(original_image_group)

        # 使用可滚动的图片标签
        self.original_image_label = ScrollableImageLabel()
        self.original_image_label.setMinimumSize(400, 400)
        original_image_layout.addWidget(self.original_image_label)

        # 原始图像信息
        self.original_info_label = QLabel("未上传图像")
        self.original_info_label.setAlignment(Qt.AlignCenter)
        self.original_info_label.setStyleSheet("color: #666; font-size: 12px; padding: 5px;")
        original_image_layout.addWidget(self.original_info_label)

        # 处理后的图像显示区域
        processed_image_group = QGroupBox("🔄 处理后图像")
        processed_image_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #ff9800;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: #fff3e0;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #e65100;
            }
        """)
        processed_image_layout = QVBoxLayout(processed_image_group)

        # 使用可滚动的图片标签
        self.processed_image_label = ScrollableImageLabel()
        self.processed_image_label.setMinimumSize(400, 400)
        processed_image_layout.addWidget(self.processed_image_label)

        # 处理后图像信息
        self.processed_info_label = QLabel("等待图像处理")
        self.processed_info_label.setAlignment(Qt.AlignCenter)
        self.processed_info_label.setStyleSheet("color: #666; font-size: 12px; padding: 5px;")
        processed_image_layout.addWidget(self.processed_info_label)

        image_display_layout.addWidget(original_image_group)
        image_display_layout.addWidget(processed_image_group)
        layout.addLayout(image_display_layout)

    def create_summary_section(self, layout):
        """创建AI分析摘要区域"""
        summary_group = QGroupBox("🔍 AI分析摘要")
        summary_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 16px;
                border: 2px solid #2196f3;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: #e3f2fd;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #1565c0;
            }
        """)
        summary_layout = QVBoxLayout(summary_group)

        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMinimumHeight(200)
        self.summary_text.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.summary_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #90caf9;
                border-radius: 8px;
                padding: 15px;
                background: white;
                font-size: 14px;
                line-height: 1.6;
                font-family: "Microsoft YaHei";
            }
            QScrollBar:vertical {
                background: #f0f0f0;
                width: 12px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #c0c0c0;
                border-radius: 6px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #a0a0a0;
            }
        """)

        summary_layout.addWidget(self.summary_text)
        layout.addWidget(summary_group)

    def create_report_section(self, layout):
        """创建完整分析报告区域"""
        report_group = QGroupBox("📋 完整分析报告")
        report_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 16px;
                border: 2px solid #9c27b0;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: #f3e5f5;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #6a1b9a;
            }
        """)
        report_layout = QVBoxLayout(report_group)

        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(300)
        self.report_text.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.report_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #ce93d8;
                border-radius: 8px;
                padding: 15px;
                background: white;
                font-size: 13px;
                line-height: 1.5;
                font-family: "Microsoft YaHei";
            }
            QScrollBar:vertical {
                background: #f0f0f0;
                width: 12px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #c0c0c0;
                border-radius: 6px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #a0a0a0;
            }
        """)

        report_layout.addWidget(self.report_text)
        layout.addWidget(report_group)

    def configure_api(self):
        """配置API"""
        current_config = self.config_manager.load_config()
        dialog = ApiConfigDialog(self, current_config)
        if dialog.exec() == QDialog.Accepted:
            try:
                if hasattr(self.qwen_model, 'update_config'):
                    self.qwen_model.update_config(dialog.current_config)
                else:
                    self.qwen_model.config = dialog.current_config
            except Exception as e:
                print(f"更新模型配置时出错: {e}")

            self.update_api_status()
            QMessageBox.information(self, "成功", "API配置保存成功！")

    def update_api_status(self):
        """更新API状态显示"""
        config = self.config_manager.load_config()
        if config and config.get('api_key'):
            provider = config.get('provider', '未知')
            self.api_status_label.setText(f"🟢 已配置 - {provider}")
            self.api_status_label.setStyleSheet("""
                QLabel {
                    background: #d1ecf1;
                    border: 1px solid #bee5eb;
                    border-radius: 6px;
                    padding: 8px 12px;
                    color: #0c5460;
                }
            """)
        else:
            self.api_status_label.setText("🔴 未配置API")
            self.api_status_label.setStyleSheet("""
                QLabel {
                    background: #fff3cd;
                    border: 1px solid #ffeaa7;
                    border-radius: 6px;
                    padding: 8px 12px;
                    color: #856404;
                }
            """)

    def select_image(self):
        """选择图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_path:
            self.image_path = file_path
            self.processed_image_path = None  # 重置处理后的图像

            # 显示原始图像
            pixmap = QPixmap(file_path)
            self.original_image_label.setPixmap(pixmap)

            # 更新原始图像信息
            file_name = os.path.basename(file_path)
            file_size = os.path.getsize(file_path) / 1024  # KB
            image_size = f"{pixmap.width()}x{pixmap.height()}"
            self.original_info_label.setText(f"📁 {file_name}\n📊 {file_size:.1f} KB | {image_size}")

            # 清空处理后的图像
            self.processed_image_label.clear()
            self.processed_info_label.setText("等待图像处理")
            self.processed_info_label.setStyleSheet("color: #666; font-size: 12px; padding: 5px;")

            # 重置进度条
            self.reset_processing_progress()

            self.announcer.speak("图片上传成功")

            # 清空分析区域
            self.summary_text.clear()
            self.report_text.clear()
            self.summary_text.setPlainText("✅ 图片上传成功\n\n请选择处理指令或点击 'API识别' 按钮开始分析。")

    def process_image(self):
        """执行图像处理"""
        if not self.image_path:
            QMessageBox.warning(self, "警告", "请先上传图片")
            self.announcer.speak("请先上传图片")
            return

        # 检查API配置
        config = self.config_manager.load_config()
        if not config or not config.get('api_key'):
            QMessageBox.warning(self, "警告", "请先配置API密钥")
            return

        # 获取处理指令
        custom_instruction = self.custom_instruction_input.text().strip()
        if custom_instruction:
            processing_instruction = custom_instruction
        else:
            processing_instruction = self.processing_combo.currentText()

        # 显示进度条
        self.show_processing_progress()
        self.processing_progress_bar.setValue(0)
        self.processing_progress_label.setText("正在初始化图像处理...")

        # 记录开始时间
        self.processing_start_time = datetime.datetime.now()
        self.processing_time_label.setText("开始时间: " + self.processing_start_time.strftime("%H:%M:%S"))
        self.processing_time_label.setVisible(True)

        self.summary_text.setPlainText(f"🔄 正在执行图像处理: {processing_instruction}\n\n请稍候...")
        self.report_text.clear()

        # 更新处理后图像状态
        self.processed_info_label.setText("处理中...")
        self.processed_info_label.setStyleSheet("color: #ff9800; font-size: 12px; padding: 5px;")

        # 创建并启动处理线程
        self.processing_thread = ImageProcessingThread(
            self.image_path,
            self.qwen_model,
            processing_instruction
        )
        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.error_occurred.connect(self.on_processing_error)
        self.processing_thread.progress_updated.connect(self.on_processing_progress_updated)
        self.processing_thread.start()

        self.announcer.speak(f"开始执行{processing_instruction}")

    def on_processing_progress_updated(self, progress, message):
        """处理进度更新"""
        self.processing_progress_bar.setValue(progress)
        self.processing_progress_label.setText(message)

        # 更新处理时间信息
        if hasattr(self, 'processing_start_time'):
            elapsed = datetime.datetime.now() - self.processing_start_time
            self.processing_time_label.setText(f"已用时: {elapsed.total_seconds():.1f}秒")

    def show_processing_progress(self):
        """显示处理进度条"""
        self.processing_progress_bar.setVisible(True)
        self.processing_progress_label.setVisible(True)
        self.processing_time_label.setVisible(True)

    def hide_processing_progress(self):
        """隐藏处理进度条"""
        self.processing_progress_bar.setVisible(False)
        self.processing_progress_label.setText("就绪")
        self.processing_time_label.setVisible(False)

    def reset_processing_progress(self):
        """重置处理进度条"""
        self.processing_progress_bar.setValue(0)
        self.processing_progress_label.setText("就绪")
        self.processing_time_label.setText("")
        self.processing_time_label.setVisible(False)

    def on_processing_finished(self, result):
        """处理完成处理"""
        # 完成进度条
        self.processing_progress_bar.setValue(100)
        self.processing_progress_label.setText("处理完成")

        # 计算总处理时间
        if hasattr(self, 'processing_start_time'):
            total_time = datetime.datetime.now() - self.processing_start_time
            self.processing_time_label.setText(f"处理完成 - 总用时: {total_time.total_seconds():.1f}秒")

        # 标准化处理结果
        standardized_result = self.standardize_processing_result(result)

        # 更新分析区域
        summary_text = self.extract_processing_summary(standardized_result)
        self.summary_text.setPlainText(summary_text)
        self.report_text.setPlainText(standardized_result.get('raw_result', ''))

        # 自动滚动到顶部
        self.summary_text.verticalScrollBar().setValue(0)
        self.report_text.verticalScrollBar().setValue(0)

        # 播报结果
        self.announcer.speak("图像处理完成")

        # 3秒后隐藏进度条
        QTimer.singleShot(3000, self.hide_processing_progress)

    def standardize_processing_result(self, result):
        """标准化处理结果"""
        raw_result = result.get('raw_result', '')
        detected_type = result.get('type', 'unknown')

        # 从原始结果中提取类型信息
        extracted_type = self.extract_egg_type_from_raw_result_accurate(raw_result)

        # 如果API返回的类型不明确，使用提取的类型
        if detected_type == 'unknown' and extracted_type != 'unknown':
            detected_type = extracted_type

        # 验证类型是否在允许范围内
        if not self.validate_egg_type(detected_type):
            detected_type = 'unknown'

        # 确定是否为正常状态
        is_normal = detected_type in self.normal_types

        return {
            'type': detected_type,
            'is_normal': is_normal,
            'raw_result': raw_result,
            'processing_description': result.get('processing_description', ''),
            'display_type': self.egg_type_mapping.get(detected_type, '未知类型')
        }

    def extract_processing_summary(self, result):
        """提取处理摘要 - 修复版"""
        processing_description = result.get('processing_description', '')
        raw_result = result.get('raw_result', '')
        egg_type = result.get('type', 'unknown')
        display_type = result.get('display_type', '未知类型')
        is_normal = result.get('is_normal', False)

        summary_lines = []

        # 处理完成状态
        summary_lines.append("🛠️ 图像处理完成")
        summary_lines.append("")

        # 处理描述
        if processing_description:
            summary_lines.append(f"• {processing_description}")
        else:
            summary_lines.append("• 图像处理已执行完成")

        # 从原始结果中提取关键信息
        analysis_info = self.extract_accurate_analysis(raw_result)

        if analysis_info:
            summary_lines.append("")
            summary_lines.append("🔍 分析结果:")
            for key, value in analysis_info.items():
                if value:  # 只显示有值的项目
                    summary_lines.append(f"• {key}: {value}")

        # 类型和状态信息
        summary_lines.append("")
        summary_lines.append("📊 综合判断:")
        status = "正常" if is_normal else "异常"
        status_emoji = "✅" if is_normal else "⚠️"
        summary_lines.append(f"• 鸡蛋类型: {display_type}")
        summary_lines.append(f"• 状态评估: {status_emoji} {status}")

        return "\n".join(summary_lines)

    def extract_accurate_analysis(self, raw_result):
        """从完整报告中提取准确的分析信息"""
        if not raw_result:
            return {}

        analysis_info = {}

        # 提取鸡蛋类型描述
        type_description = self.extract_type_description(raw_result)
        if type_description:
            analysis_info['类型描述'] = type_description

        # 提取分析理由
        reason = self.extract_analysis_reason(raw_result)
        if reason:
            analysis_info['分析理由'] = reason

        # 提取表面状态
        surface_state = self.extract_surface_state(raw_result)
        if surface_state:
            analysis_info['表面状态'] = surface_state

        # 提取颜色特征
        color_feature = self.extract_color_feature(raw_result)
        if color_feature:
            analysis_info['颜色特征'] = color_feature

        return analysis_info

    def extract_type_description(self, raw_result):
        """提取类型描述"""
        # 查找包含类型描述的句子
        lines = raw_result.split('\n')
        for line in lines:
            line = line.strip()
            if '鸡蛋类型:' in line or '类型:' in line or 'type:' in line.lower():
                # 提取类型描述部分
                parts = line.split(':', 1)
                if len(parts) > 1:
                    description = parts[1].strip()
                    # 清理文本
                    description = re.sub(r'[•\-*]', '', description).strip()
                    if description and len(description) < 100:
                        return description
        return None

    def extract_analysis_reason(self, raw_result):
        """提取分析理由"""
        lines = raw_result.split('\n')
        for i, line in enumerate(lines):
            line = line.strip()
            if '分析理由:' in line or '分析原因:' in line or '理由:' in line:
                # 尝试获取下一行作为详细理由
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if next_line and len(next_line) < 150:
                        return next_line
                # 或者从当前行提取
                parts = line.split(':', 1)
                if len(parts) > 1:
                    reason = parts[1].strip()
                    if reason and len(reason) < 150:
                        return reason
        return None

    def extract_surface_state(self, raw_result):
        """提取表面状态"""
        lines = raw_result.split('\n')
        for line in lines:
            line = line.strip().lower()
            # 查找包含表面状态信息的行
            if any(keyword in line for keyword in ['污渍', '斑点', '裂纹', '光滑', '完整', 'dirty', 'crack', 'clean']):
                # 检查是否是描述性的句子
                if len(line) > 10 and len(line) < 120:
                    clean_line = re.sub(r'[•\-*]', '', line).strip()
                    return clean_line
        return None

    def extract_color_feature(self, raw_result):
        """提取颜色特征"""
        lines = raw_result.split('\n')
        for line in lines:
            line = line.strip().lower()
            # 查找包含颜色信息的行
            if any(keyword in line for keyword in ['白色', '棕色', '褐色', 'white', 'brown']):
                # 检查是否是描述性的句子
                if len(line) > 8 and len(line) < 100:
                    clean_line = re.sub(r'[•\-*]', '', line).strip()
                    return clean_line
        return None

    def on_processing_error(self, error_msg):
        """处理错误处理"""
        # 更新进度条状态
        self.processing_progress_bar.setValue(0)
        self.processing_progress_label.setText("处理失败")
        self.processing_progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #b0bec5;
                border-radius: 6px;
                text-align: center;
                height: 25px;
                font-size: 12px;
                background: #f5f5f5;
            }
            QProgressBar::chunk {
                background: #f44336;
                border-radius: 5px;
            }
        """)

        # 更新处理后图像状态
        self.processed_info_label.setText("❌ 处理失败")
        self.processed_info_label.setStyleSheet("color: #f44336; font-size: 12px; padding: 5px;")

        # 更新分析区域显示错误信息
        self.summary_text.setPlainText(f"❌ 图像处理失败\n\n错误信息: {error_msg}")
        self.report_text.setPlainText(f"详细错误信息:\n{error_msg}")

        QMessageBox.critical(self, "错误", f"图像处理失败: {error_msg}")
        self.announcer.speak_status("error", "图像处理失败")

        # 5秒后重置进度条
        QTimer.singleShot(5000, self.reset_processing_progress)

    def reset_image(self):
        """重置图像到原始状态"""
        if self.image_path:
            # 重新显示原始图像
            pixmap = QPixmap(self.image_path)
            self.original_image_label.setPixmap(pixmap)

            # 清空处理后的图像
            self.processed_image_label.clear()
            self.processed_info_label.setText("等待图像处理")
            self.processed_info_label.setStyleSheet("color: #666; font-size: 12px; padding: 5px;")

            self.processed_image_path = None

            # 重置进度条
            self.reset_processing_progress()
            self.processing_progress_bar.setStyleSheet("""
                QProgressBar {
                    border: 1px solid #b0bec5;
                    border-radius: 6px;
                    text-align: center;
                    height: 25px;
                    font-size: 12px;
                    background: #f5f5f5;
                }
                QProgressBar::chunk {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #9c27b0, stop:1 #7b1fa2);
                    border-radius: 5px;
                }
            """)

            self.summary_text.setPlainText("🔄 已重置到原始图像")
            self.announcer.speak("图像已重置")

    def detect_with_api(self):
        """使用API进行识别"""
        # 使用处理后的图像（如果有），否则使用原始图像
        detection_image_path = self.processed_image_path or self.image_path

        if not detection_image_path:
            QMessageBox.warning(self, "警告", "请先上传图片")
            self.announcer.speak("请先上传图片")
            return

        # 检查API配置
        config = self.config_manager.load_config()
        if not config or not config.get('api_key'):
            QMessageBox.warning(self, "警告", "请先配置API密钥")
            return

        # 显示进度条
        self.processing_progress_bar.setVisible(True)
        self.processing_progress_bar.setValue(0)
        self.processing_progress_label.setText("正在调用API进行识别...")
        self.summary_text.setPlainText("🔄 正在调用API进行识别...\n\n请稍候...")
        self.report_text.clear()

        # 创建并启动识别线程
        self.recognition_thread = QwenRecognitionThread(detection_image_path, self.qwen_model)
        self.recognition_thread.finished.connect(self.on_recognition_finished)
        self.recognition_thread.error_occurred.connect(self.on_recognition_error)
        self.recognition_thread.start()

        # 模拟进度更新
        self.progress_timer = QTimer()
        self.progress_timer.timeout.connect(self.update_progress)
        self.progress_value = 0
        self.progress_timer.start(100)

        self.announcer.speak_status("start")

    def update_progress(self):
        """更新进度条"""
        if self.progress_value < 90:
            self.progress_value += 5
            self.processing_progress_bar.setValue(self.progress_value)

            if self.progress_value < 30:
                self.processing_progress_label.setText("正在连接API...")
            elif self.progress_value < 60:
                self.processing_progress_label.setText("正在分析图片...")
            else:
                self.processing_progress_label.setText("正在处理结果...")

    def on_recognition_finished(self, result):
        """识别完成处理"""
        # 停止进度条定时器
        if hasattr(self, 'progress_timer'):
            self.progress_timer.stop()

        # 完成进度条
        self.processing_progress_bar.setValue(100)
        self.processing_progress_label.setText("识别完成")

        # 验证和标准化识别结果
        standardized_result = self.standardize_recognition_result(result)

        # 更新分析区域
        summary_text = self.extract_recognition_summary(standardized_result)
        self.summary_text.setPlainText(summary_text)
        self.report_text.setPlainText(standardized_result.get('raw_result', ''))

        # 自动滚动到顶部
        self.summary_text.verticalScrollBar().setValue(0)
        self.report_text.verticalScrollBar().setValue(0)

        # 记录到数据库和表格
        self._record_detection_result(standardized_result)

        # 播报结果
        egg_type = standardized_result['display_type']
        status = "正常" if standardized_result['is_normal'] else "异常"
        self.announcer.speak(f"识别完成，{egg_type}，状态{status}")

        # 2秒后隐藏进度条
        QTimer.singleShot(2000, self.hide_processing_progress)

    def standardize_recognition_result(self, result):
        """标准化识别结果，确保类型一致性"""
        raw_result = result.get('raw_result', '')
        detected_type = result.get('type', 'unknown')

        # 从原始结果中提取类型信息 - 使用更精确的提取方法
        extracted_type = self.extract_egg_type_from_raw_result_accurate(raw_result)

        # 优先使用从完整报告中提取的类型
        if extracted_type != 'unknown':
            detected_type = extracted_type
        elif detected_type == 'unknown' and extracted_type != 'unknown':
            detected_type = extracted_type

        # 验证类型是否在允许范围内
        if not self.validate_egg_type(detected_type):
            detected_type = 'unknown'

        # 根据完整报告确定状态
        is_normal = self.determine_normal_status(raw_result, detected_type)

        return {
            'type': detected_type,
            'is_normal': is_normal,
            'raw_result': raw_result,
            'time_ms_raw': result.get('time_ms_raw', 0),
            'display_type': self.egg_type_mapping.get(detected_type, '未知类型')
        }

    def extract_egg_type_from_raw_result_accurate(self, raw_result):
        """从原始结果中精确提取鸡蛋类型"""
        if not raw_result:
            return 'unknown'

        raw_result_lower = raw_result.lower()

        # 使用更精确的匹配模式，优先匹配完整类型
        patterns = [
            (r'white-egg-dirty', 'white-egg-dirty'),
            (r'white-egg-crack', 'white-egg-crack'),
            (r'brown-egg-dirty', 'brown-egg-dirty'),
            (r'brown-egg-crack', 'brown-egg-crack'),
            (r'white-egg', 'white-egg'),
            (r'brown-egg', 'brown-egg'),
            (r'whiteeggdirty', 'white-egg-dirty'),
            (r'whiteeggcrack', 'white-egg-crack'),
            (r'browneggdirty', 'brown-egg-dirty'),
            (r'browneggcrack', 'brown-egg-crack'),
            (r'白色.*污渍', 'white-egg-dirty'),
            (r'白色.*裂纹', 'white-egg-crack'),
            (r'棕色.*污渍', 'brown-egg-dirty'),
            (r'棕色.*裂纹', 'brown-egg-crack'),
            (r'白色鸡蛋', 'white-egg'),
            (r'棕色鸡蛋', 'brown-egg')
        ]

        for pattern, egg_type in patterns:
            if re.search(pattern, raw_result_lower):
                return egg_type

        return 'unknown'

    def determine_normal_status(self, raw_result, egg_type):
        """根据完整报告确定状态"""
        # 首先从完整报告中提取状态
        status_from_report = self.extract_status_from_raw_result(raw_result)
        if status_from_report == "正常":
            return True
        elif status_from_report == "异常":
            return False

        # 如果没有明确的状态，根据类型判断
        return egg_type in self.normal_types

    def extract_status_from_raw_result(self, raw_result):
        """从原始结果中提取状态评估"""
        lines = raw_result.split('\n')
        for line in lines:
            line = line.strip()
            if '状态评估:' in line or '状态:' in line or 'status:' in line.lower():
                parts = line.split(':', 1)
                if len(parts) > 1:
                    status = parts[1].strip()
                    if '异常' in status:
                        return "异常"
                    elif '正常' in status:
                        return "正常"
        return None

    def extract_recognition_summary(self, result):
        """提取识别摘要 - 修复版"""
        egg_type = result['type']
        display_type = result['display_type']
        is_normal = result['is_normal']
        raw_result = result['raw_result']

        summary_lines = []
        summary_lines.append("🔍 鸡蛋识别结果")
        summary_lines.append("")

        # 从完整报告中提取准确的分析信息
        accurate_analysis = self.extract_accurate_analysis(raw_result)

        if accurate_analysis:
            for key, value in accurate_analysis.items():
                if value:
                    summary_lines.append(f"• {key}: {value}")

        # 类型和状态信息 - 确保与完整报告一致
        summary_lines.append("")
        summary_lines.append("📊 综合判断:")

        # 直接从完整报告中提取状态评估
        status_from_report = self.extract_status_from_raw_result(raw_result)
        if status_from_report:
            status = status_from_report
            status_emoji = "⚠️" if status == "异常" else "✅"
        else:
            status = "异常" if not is_normal else "正常"
            status_emoji = "⚠️" if not is_normal else "✅"

        summary_lines.append(f"• 识别类型: {display_type}")
        summary_lines.append(f"• 状态评估: {status_emoji} {status}")

        # 处理时间信息
        if result.get('time_ms_raw'):
            summary_lines.append(f"• 处理时间: {result['time_ms_raw']}ms")

        summary_lines.append("")
        summary_lines.append("📋 详细信息请查看完整报告")

        return "\n".join(summary_lines)

    def validate_egg_type(self, egg_type):
        """验证鸡蛋类型是否在允许的范围内"""
        valid_types = [
            'brown-egg', 'brown-egg-crack', 'brown-egg-dirty',
            'white-egg', 'white-egg-crack', 'white-egg-dirty'
        ]
        return egg_type in valid_types

    def on_recognition_error(self, error_msg):
        """识别错误处理"""
        # 停止进度条定时器
        if hasattr(self, 'progress_timer'):
            self.progress_timer.stop()

        self.processing_progress_bar.setVisible(False)
        self.processing_progress_label.setText("识别失败")

        # 更新分析区域显示错误信息
        self.summary_text.setPlainText(f"❌ 识别失败\n\n错误信息: {error_msg}")
        self.report_text.setPlainText(f"详细错误信息:\n{error_msg}")

        QMessageBox.critical(self, "错误", f"API识别失败: {error_msg}")
        self.announcer.speak_status("error", "API识别失败")

    def _record_detection_result(self, result):
        """记录检测结果到数据库和表格"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        egg_type = result['type']
        display_type = result['display_type']
        status = "正常" if result['is_normal'] else "异常"

        # 添加到记录表格
        row = self.record_table.rowCount()
        self.record_table.insertRow(row)

        self.record_table.setItem(row, 0, QTableWidgetItem(timestamp))
        self.record_table.setItem(row, 1, QTableWidgetItem("API"))
        self.record_table.setItem(row, 2, QTableWidgetItem(display_type))
        self.record_table.setItem(row, 3, QTableWidgetItem(status))
        self.record_table.setItem(row, 4, QTableWidgetItem(f"{result.get('time_ms_raw', 0)}ms"))

        # 保存到数据库
        if self.db and self.current_user and self.image_path:
            result_data = {
                'type': egg_type,
                'display_type': display_type,
                'is_normal': result['is_normal'],
                'status': status,
                'raw_result': result['raw_result'],
                'time_ms_raw': result.get('time_ms_raw', 0)
            }
            try:
                self.db.save_detection_result(
                    self.current_user['id'],
                    self.image_path,
                    result_data,
                    "type"
                )
            except Exception as e:
                print(f"保存到数据库失败: {e}")
