import cv2
import datetime
import time
import numpy as np
import requests
import base64
import json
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
from PySide6.QtCore import Qt, QThread, Signal
from Camera import CameraDialog
from DetectionModel import DetectionModel
from StatsCard import StatsCard
from ZoomableImageLabel import ZoomableImageLabel
from DetectionRenderer import DetectionRenderer
from APIMattingService import ImagePreprocessor, APIMattingService
import math
import random


# --------------------------- Thompson Sampling 算法 ---------------------------
class ThompsonSampling:
    """Thompson Sampling算法用于动态选择检测模型"""

    def __init__(self, models):
        """
        初始化Thompson Sampling算法

        Args:
            models: 模型列表，每个模型包含名称和初始参数
        """
        self.models = models
        # 每个模型的成功次数和总尝试次数
        self.successes = {model['name']: 1 for model in models}  # Beta分布alpha参数
        self.failures = {model['name']: 1 for model in models}  # Beta分布beta参数
        self.total_attempts = {model['name']: 0 for model in models}

    def select_model(self):
        """根据Thompson Sampling选择模型"""
        sampled_values = {}

        for model in self.models:
            name = model['name']
            # 从Beta分布中采样
            alpha = self.successes[name]
            beta = self.failures[name]
            sampled_value = np.random.beta(alpha, beta)
            sampled_values[name] = sampled_value

        # 选择采样值最大的模型
        selected_model = max(sampled_values, key=sampled_values.get)
        return selected_model, sampled_values

    def update_model_performance(self, model_name, success):
        """更新模型性能"""
        if success:
            self.successes[model_name] += 1
        else:
            self.failures[model_name] += 1

        self.total_attempts[model_name] += 1

    def get_model_stats(self):
        """获取模型统计信息"""
        stats = {}
        for model in self.models:
            name = model['name']
            total = self.successes[name] + self.failures[name] - 2  # 减去初始值
            if total > 0:
                success_rate = (self.successes[name] - 1) / total
            else:
                success_rate = 0.5  # 默认值
            stats[name] = {
                'success_rate': success_rate,
                'total_attempts': self.total_attempts[name],
                'beta_params': (self.successes[name], self.failures[name])
            }
        return stats


# --------------------------- 置信度校准 ---------------------------
class ConfidenceCalibrator:
    """置信度校准器"""

    def __init__(self):
        self.calibration_data = {}

    def calibrate_confidence(self, raw_confidence, model_type, class_name):
        """
        校准置信度

        Args:
            raw_confidence: 原始置信度
            model_type: 模型类型 ('yolo' 或 'llm')
            class_name: 类别名称

        Returns:
            校准后的置信度
        """
        # 基于模型类型和类别的校准因子
        calibration_factors = {
            'yolo': {
                'brow-egg-dirty': 0.88,
                'brown-egg': 0.95,
                'brown-egg-crack': 0.92,
                'white-egg': 0.95,
                'white-egg-crack': 0.92,
                'white-egg-dirty': 0.88,
            },
            'llm': {
                'brow-egg-dirty': 0.92,
                'brown-egg': 0.92,
                'brown-egg-crack': 0.80,
                'white-egg': 0.85,
                'white-egg-crack': 0.82,
                'white-egg-dirty': 0.88,
            }
        }

        factor = calibration_factors.get(model_type, {}).get(class_name, 0.9)
        calibrated = raw_confidence * factor

        # 确保置信度在合理范围内
        return min(1.0, max(0.0, calibrated))

    def update_calibration(self, model_type, class_name, was_correct):
        """基于反馈更新校准参数"""
        key = f"{model_type}_{class_name}"
        if key not in self.calibration_data:
            self.calibration_data[key] = {'correct': 0, 'total': 0}

        self.calibration_data[key]['total'] += 1
        if was_correct:
            self.calibration_data[key]['correct'] += 1


# --------------------------- 大模型API检测器 ---------------------------
class LLMAPIDetector:
    """大模型API检测器"""

    def __init__(self, api_key=None):
        self.api_key = api_key
        self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"  # 示例URL

    def set_api_key(self, api_key):
        """设置API密钥"""
        self.api_key = api_key

    def detect_image(self, image_path, classes):
        """
        使用大模型API进行图像检测

        Args:
            image_path: 图像路径
            classes: 可检测的类别列表

        Returns:
            检测结果列表
        """
        if not self.api_key:
            raise ValueError("API密钥未设置")

        try:
            # 读取并编码图像
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')

            # 构建提示词
            class_descriptions = {
                'brow-egg-dirty': '棕色脏鸡蛋',
                'brown-egg': '棕色鸡蛋',
                'brown-egg-crack': '棕色裂纹鸡蛋',
                'white-egg': '白色鸡蛋',
                'white-egg-crack': '白色裂纹鸡蛋',
                'white-egg-dirty': '白色脏鸡蛋',
            }

            prompt = f"""
            请分析这张鸡蛋图像，检测并识别其中的鸡蛋类型和状态。

            可识别的类别：
            {', '.join([f"{cls}: {class_descriptions.get(cls, '')}" for cls in classes])}

            请以JSON格式返回检测结果，格式如下：
            {{
                "detections": [
                    {{
                        "class": "类别名称",
                        "confidence": 置信度(0-1),
                        "bbox": [x1, y1, x2, y2]  # 边界框坐标
                    }}
                ]
            }}

            如果没有检测到任何鸡蛋，返回空数组。
            """

            # 构建请求数据
            payload = {
                "model": "gpt-4-vision-preview",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 1000
            }

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }

            # 发送请求
            response = requests.post(self.base_url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()

            result = response.json()
            content = result['choices'][0]['message']['content']

            # 解析JSON响应
            try:
                # 提取JSON部分
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = content[json_start:json_end]
                    detection_result = json.loads(json_str)
                    return detection_result.get('detections', [])
                else:
                    return []

            except json.JSONDecodeError:
                # 如果JSON解析失败，尝试从文本中提取信息
                return self._parse_text_response(content, classes)

        except Exception as e:
            raise Exception(f"API检测失败: {str(e)}")

    def _parse_text_response(self, text, classes):
        """从文本响应中解析检测结果"""
        detections = []
        lines = text.split('\n')

        for line in lines:
            line = line.strip().lower()
            for cls in classes:
                if cls in line:
                    # 简单提取置信度
                    confidence = 0.7  # 默认置信度
                    if 'confidence' in line or '置信度' in line:
                        try:
                            # 尝试提取数字
                            import re
                            numbers = re.findall(r'\d+\.\d+', line)
                            if numbers:
                                confidence = float(numbers[0])
                        except:
                            pass

                    detections.append({
                        'class': cls,
                        'confidence': confidence,
                        'bbox': [0, 0, 100, 100]  # 默认边界框
                    })

        return detections


# --------------------------- 自适应权重融合 ---------------------------
class AdaptiveWeightFusion:
    """自适应权重融合器"""

    def __init__(self):
        self.model_weights = {
            'yolo': 0.6,  # YOLO初始权重
            'llm': 0.4  # LLM初始权重
        }
        self.performance_history = {'yolo': [], 'llm': []}

    def calculate_adaptive_weights(self, yolo_detections, llm_detections, image_size):
        """
        计算自适应权重

        Args:
            yolo_detections: YOLO检测结果
            llm_detections: LLM检测结果
            image_size: 图像尺寸 (width, height)

        Returns:
            调整后的权重字典
        """
        weights = self.model_weights.copy()

        # 基于检测数量调整权重
        yolo_count = len(yolo_detections)
        llm_count = len(llm_detections)

        if yolo_count > 0 and llm_count > 0:
            # 两个模型都检测到目标，保持原有权重
            pass
        elif yolo_count > 0 and llm_count == 0:
            # 只有YOLO检测到目标，增加YOLO权重
            weights['yolo'] = 0.8
            weights['llm'] = 0.2
        elif yolo_count == 0 and llm_count > 0:
            # 只有LLM检测到目标，增加LLM权重
            weights['yolo'] = 0.3
            weights['llm'] = 0.7
        else:
            # 都没有检测到目标，保持原有权重
            pass

        return weights

    def update_weights_based_performance(self, model_type, was_correct):
        """基于性能反馈更新权重"""
        self.performance_history[model_type].append(1 if was_correct else 0)

        # 只保留最近20次记录
        if len(self.performance_history[model_type]) > 20:
            self.performance_history[model_type].pop(0)

        # 计算性能得分并更新权重
        for model in ['yolo', 'llm']:
            history = self.performance_history[model]
            if history:
                performance = sum(history) / len(history)
                # 基于性能调整权重
                self.model_weights[model] = 0.3 + 0.4 * performance  # 在0.3-0.7之间


# --------------------------- 冲突解决机制 ---------------------------
class ConflictResolver:
    """三级冲突解决机制"""

    def __init__(self, calibrator, weight_fusion):
        self.calibrator = calibrator
        self.weight_fusion = weight_fusion
        self.conflict_history = []

    def resolve_conflicts(self, yolo_results, llm_results, image_size):
        """
        解决检测结果冲突

        Args:
            yolo_results: YOLO检测结果
            llm_results: LLM检测结果
            image_size: 图像尺寸

        Returns:
            融合后的最终结果
        """
        # 第一级：简单匹配和融合
        merged_results = self._level1_fusion(yolo_results, llm_results, image_size)

        # 第二级：置信度加权决策
        final_results = self._level2_confidence_weighting(merged_results)

        # 第三级：人工规则修正
        final_results = self._level3_rule_based_correction(final_results)

        return final_results

    def _level1_fusion(self, yolo_results, llm_results, image_size):
        """第一级：基于IoU的简单融合"""
        merged = []
        matched_llm = set()

        for yolo_det in yolo_results:
            best_match = None
            best_iou = 0.3  # IoU阈值

            for i, llm_det in enumerate(llm_results):
                if i in matched_llm:
                    continue

                iou = self._calculate_iou(yolo_det['bbox'], llm_det['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_match = (i, llm_det)

            if best_match:
                # 匹配成功，融合结果
                llm_idx, llm_det = best_match
                fused_det = self._fuse_detections(yolo_det, llm_det)
                merged.append(fused_det)
                matched_llm.add(llm_idx)
            else:
                # 没有匹配，保留YOLO结果但降低置信度
                yolo_det['confidence'] *= 0.8
                merged.append(yolo_det)

        # 添加未匹配的LLM检测结果
        for i, llm_det in enumerate(llm_results):
            if i not in matched_llm:
                llm_det['confidence'] *= 0.7  # 降低置信度
                merged.append(llm_det)

        return merged

    def _level2_confidence_weighting(self, merged_results):
        """第二级：置信度加权决策"""
        weights = self.weight_fusion.model_weights

        for det in merged_results:
            if 'yolo_confidence' in det and 'llm_confidence' in det:
                # 加权融合置信度
                det['confidence'] = (
                        weights['yolo'] * det['yolo_confidence'] +
                        weights['llm'] * det['llm_confidence']
                )
            elif 'yolo_confidence' in det:
                det['confidence'] = det['yolo_confidence'] * 0.9
            elif 'llm_confidence' in det:
                det['confidence'] = det['llm_confidence'] * 0.8

        return merged_results

    def _level3_rule_based_correction(self, results):
        """第三级：基于人工规则的修正"""
        corrected_results = []

        for det in results:
            corrected_det = det.copy()

            # 规则1：高置信度的正常鸡蛋优先
            if det['class'] in ['brown-egg', 'white-egg'] and det['confidence'] > 0.8:
                # 检查周围是否有异常鸡蛋
                has_nearby_abnormal = self._check_nearby_abnormal(det, results)
                if has_nearby_abnormal:
                    corrected_det['confidence'] *= 0.9  # 稍微降低置信度

            # 规则2：异常鸡蛋需要更高置信度阈值
            if det['class'] in ['blood-egg', 'broken-egg', 'dirty-egg']:
                if det['confidence'] < 0.6:
                    continue  # 过滤低置信度异常检测

            corrected_results.append(corrected_det)

        return corrected_results

    def _calculate_iou(self, bbox1, bbox2):
        """计算IoU"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        if x2 < x1 or y2 < y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def _fuse_detections(self, yolo_det, llm_det):
        """融合两个检测结果"""
        # 使用YOLO的边界框（通常更准确）
        fused_bbox = yolo_det['bbox']

        # 校准置信度
        yolo_conf = self.calibrator.calibrate_confidence(
            yolo_det['confidence'], 'yolo', yolo_det['class']
        )
        llm_conf = self.calibrator.calibrate_confidence(
            llm_det['confidence'], 'llm', llm_det['class']
        )

        # 选择类别 - 基于置信度和模型权重
        weights = self.weight_fusion.model_weights
        yolo_score = yolo_conf * weights['yolo']
        llm_score = llm_conf * weights['llm']

        if yolo_score >= llm_score:
            selected_class = yolo_det['class']
            final_confidence = yolo_conf
        else:
            selected_class = llm_det['class']
            final_confidence = llm_conf

        return {
            'class': selected_class,
            'confidence': final_confidence,
            'bbox': fused_bbox,
            'yolo_confidence': yolo_conf,
            'llm_confidence': llm_conf,
            'source': 'fused'
        }

    def _check_nearby_abnormal(self, detection, all_detections, distance_threshold=50):
        """检查附近是否有异常检测"""
        for other_det in all_detections:
            if other_det['class'] in ['blood-egg', 'broken-egg', 'dirty-egg']:
                # 计算中心点距离
                center1 = self._get_bbox_center(detection['bbox'])
                center2 = self._get_bbox_center(other_det['bbox'])
                distance = math.sqrt((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2)

                if distance < distance_threshold:
                    return True
        return False

    def _get_bbox_center(self, bbox):
        """获取边界框中心点"""
        return [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]


# --------------------------- 检测管理器 ---------------------------
class DetectionManager:
    """综合检测管理器"""

    def __init__(self):
        self.thompson_sampling = ThompsonSampling([
            {'name': 'yolo_only'},
            {'name': 'llm_only'},
            {'name': 'fusion'}
        ])
        self.calibrator = ConfidenceCalibrator()
        self.weight_fusion = AdaptiveWeightFusion()
        self.conflict_resolver = ConflictResolver(self.calibrator, self.weight_fusion)
        self.llm_detector = LLMAPIDetector()

    def set_llm_api_key(self, api_key):
        """设置LLM API密钥"""
        self.llm_detector.set_api_key(api_key)

    def detect_with_fusion(self, image_path, yolo_model, classes):
        """
        使用融合策略进行检测

        Args:
            image_path: 图像路径
            yolo_model: YOLO模型
            classes: 类别列表

        Returns:
            融合后的检测结果
        """
        # 选择检测策略
        strategy, scores = self.thompson_sampling.select_model()
        print(f"选择检测策略: {strategy}, 采样分数: {scores}")

        # 执行YOLO检测
        yolo_results = self._yolo_detect(image_path, yolo_model, classes)

        if strategy == 'yolo_only':
            final_results = yolo_results
            llm_results = []
        else:
            # 执行LLM检测
            try:
                llm_results = self.llm_detector.detect_image(image_path, classes)
                # 转换LLM结果格式
                llm_results = self._format_llm_results(llm_results)

                if strategy == 'llm_only':
                    final_results = llm_results
                else:  # fusion
                    final_results = self.conflict_resolver.resolve_conflicts(
                        yolo_results, llm_results, self._get_image_size(image_path)
                    )

            except Exception as e:
                print(f"LLM检测失败: {e}")
                final_results = yolo_results
                llm_results = []

        # 记录检测结果用于后续性能评估
        self._record_detection_metrics(strategy, yolo_results, llm_results, final_results)

        return final_results, strategy, {
            'yolo_results': yolo_results,
            'llm_results': llm_results,
            'thompson_scores': scores
        }

    def _yolo_detect(self, image_path, yolo_model, classes):
        """执行YOLO检测"""
        results = yolo_model(image_path)
        detections = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                confidence = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = classes[cls_id] if cls_id < len(classes) else f"class_{cls_id}"

                detections.append({
                    'class': class_name,
                    'confidence': confidence,
                    'bbox': [x1, y1, x2, y2],
                    'source': 'yolo'
                })

        return detections

    def _format_llm_results(self, llm_results):
        """格式化LLM检测结果"""
        formatted = []
        for i, det in enumerate(llm_results):
            formatted.append({
                'class': det.get('class', 'unknown'),
                'confidence': det.get('confidence', 0.5),
                'bbox': det.get('bbox', [10 + i * 50, 10 + i * 50, 60 + i * 50, 60 + i * 50]),
                'source': 'llm'
            })
        return formatted

    def _get_image_size(self, image_path):
        """获取图像尺寸"""
        img = cv2.imread(image_path)
        if img is not None:
            return img.shape[1], img.shape[0]  # width, height
        return (640, 480)  # 默认尺寸

    def _record_detection_metrics(self, strategy, yolo_results, llm_results, final_results):
        """记录检测指标（在实际应用中应该基于真实标签进行评估）"""
        # 这里简化处理，实际应用中应该与真实标签比较
        # 假设最终结果比单一模型更好
        if strategy == 'fusion' and yolo_results and llm_results:
            self.thompson_sampling.update_model_performance('fusion', True)
        elif strategy == 'yolo_only' and yolo_results:
            self.thompson_sampling.update_model_performance('yolo_only', True)
        elif strategy == 'llm_only' and llm_results:
            self.thompson_sampling.update_model_performance('llm_only', True)


# --------------------------- 更新ImageTab类 ---------------------------
class ImageTab(QWidget):
    """优化后的图像检测标签页，包含大模型API融合检测"""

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

    # 其余方法保持不变...
    def create_api_config_section(self):
        """创建API配置区域"""
        # 实现保持不变...
        pass

    def create_preprocessing_section(self):
        """创建图像预处理控制区域"""
        # 实现保持不变...
        pass

    def create_header_section(self):
        """创建标题区域"""
        # 实现保持不变...
        pass

    def create_button_section(self):
        """创建按钮区域"""
        # 实现保持不变...
        pass

    def create_progress_section(self):
        """创建进度条区域"""
        # 实现保持不变...
        pass

    def create_stats_section(self):
        """创建统计卡片区域"""
        # 实现保持不变...
        pass

    def create_image_section(self):
        """创建图片显示区域"""
        # 实现保持不变...
        pass

    def create_result_section(self):
        """创建结果表格区域"""
        # 实现保持不变...
        pass

    def get_button_style(self, color1, color2):
        # 实现保持不变...
        pass

    def select_image(self):
        # 实现保持不变...
        pass

    def display_image(self, file_path, label):
        # 实现保持不变...
        pass

    def apply_preprocessing(self, image):
        # 实现保持不变...
        pass

    def preview_preprocessing(self):
        # 实现保持不变...
        pass

    def _convert_to_detection_format(self, result):
        # 实现保持不变...
        pass

    def update_stats_cards(self, total, good, bad, processing_time):
        # 实现保持不变...
        pass

    def on_table_selection_changed(self):
        # 实现保持不变...
        pass

    def highlight_detection(self, detection):
        # 实现保持不变...
        pass

    def save_result_image(self):
        # 实现保持不变...
        pass

    def reset_image_views(self):
        # 实现保持不变...
        pass

    def reset_detection_state(self):
        # 实现保持不变...
        pass

    def start_camera_detection(self):
        # 实现保持不变...
        pass

    def _add_to_record_table(self, timestamp, source, cls, confidence, bbox):
        # 实现保持不变...
        pass