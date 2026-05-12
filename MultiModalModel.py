import base64
import requests
import json
import time
from PySide6.QtCore import QObject, Signal


class MultiModalModel(QObject):
    """多模态模型基类"""

    # 定义信号
    recognition_finished = Signal(dict)
    processing_finished = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self):
        super().__init__()
        self.config = {
            'provider': 'Qwen-VL-Plus',
            'api_key': '',
            'base_url': '',
            'model': '',
            'timeout': 30,
            'max_tokens': 500,
            'custom_payload': None,
            'custom_headers': None,
        }

    def update_config(self, new_config):
        """更新配置"""
        self.config.update(new_config)

    def encode_image_to_base64(self, image_path):
        """将图像编码为base64"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            raise Exception(f"图像编码失败: {str(e)}")

    def recognize_egg_type(self, image_path):
        """识别鸡蛋类型 - 由子类实现"""
        raise NotImplementedError("子类必须实现此方法")

    def process_image_with_instruction(self, image_path, processing_instruction):
        """根据指令处理图像 - 由子类实现"""
        raise NotImplementedError("子类必须实现此方法")

    def validate_model_config(self):
        """验证模型配置是否支持图像输入"""
        provider = self.config.get('provider', '')
        model = self.config.get('model', '')

        vision_models = {
            'Qwen-VL-Plus': ['qwen-vl-plus', 'qwen-vl-chat', 'qwen-vl-max'],
            'OpenAI': ['gpt-4-vision-preview', 'gpt-4-turbo', 'gpt-4o'],
            'Google-Gemini': ['gemini-pro-vision', 'gemini-1.5-pro', 'gemini-1.5-flash'],
            'Baidu-Wenxin': ['ernie-vilg-v2', 'ernie-vilg'],
            'Custom-API': []  # 自定义API不验证模型
        }

        supported_models = vision_models.get(provider, [])
        if model not in supported_models and provider != 'Custom-API' and supported_models:
            raise ValueError(f"模型 '{model}' 不支持图像输入。请使用: {', '.join(supported_models)}")

    def _build_processing_prompt(self):
        """根据处理指令构建提示词"""
        base_prompt = "请分析这张鸡蛋图片，并按照以下要求进行处理："

        processing_prompts = {
            "背景移除": "请移除图片背景，只保留鸡蛋主体，便于后续识别分析",
            "增强对比度": "请增强图片的对比度，使鸡蛋表面特征更清晰",
            "调整亮度": "请调整图片的亮度，使鸡蛋颜色和纹理更明显",
            "色彩增强": "请增强图片的色彩饱和度，突出鸡蛋的颜色特征",
            "锐化处理": "请对图片进行锐化处理，使鸡蛋边缘和表面纹理更清晰",
            "降噪处理": "请对图片进行降噪处理，减少噪点干扰，便于识别裂纹和污渍",
            "黑白效果": "请将图片转换为黑白效果，突出纹理特征",
            "复古效果": "请为图片添加复古滤镜效果",
            "细节增强": "请增强鸡蛋表面的细节表现力，便于识别微小特征",
            "自动优化": "请对图片进行全面的自动优化处理，便于鸡蛋类型识别"
        }

        instruction_text = processing_prompts.get(
            self.processing_instruction,
            self.processing_instruction
        )

        # 在处理后也要求进行类型分析
        analysis_prompt = """

    在处理完成后，请同时分析鸡蛋的类型和状态：
    - 鸡蛋颜色：棕色或白色
    - 表面状态：完整、裂纹或污渍
    - 类型判断：brown-egg, brown-egg-crack, brown-egg-dirty, white-egg, white-egg-crack, 或 white-egg-dirty
    """

        return f"{base_prompt}\n\n{instruction_text}{analysis_prompt}"
    def _parse_recognition_result(self, content):
        """解析识别结果"""
        try:
            result = {
                'type': self._extract_egg_type(content),
                'is_normal': self._check_if_normal(content),
                'raw_result': content,
                'time_ms_raw': int(time.time() * 1000)
            }
            return result
        except Exception as e:
            raise Exception(f"解析识别结果失败: {str(e)}")

    def _parse_processing_result(self, content, instruction):
        """解析处理结果"""
        try:
            result = {
                'processing_instruction': instruction,
                'processing_description': content,
                'raw_result': content,
                'time_ms_raw': int(time.time() * 1000),
                'processed_image_path': None
            }
            return result
        except Exception as e:
            raise Exception(f"解析处理结果失败: {str(e)}")

    def _extract_egg_type(self, content):
        """从内容中提取鸡蛋类型"""
        content_lower = content.lower()
        if any(word in content_lower for word in ['褐壳', '棕色', 'brown']):
            return '褐壳鸡蛋'
        elif any(word in content_lower for word in ['白壳', '白色', 'white']):
            return '白壳鸡蛋'
        elif any(word in content_lower for word in ['破壳', '裂纹', 'cracked']):
            return '破壳鸡蛋'
        elif any(word in content_lower for word in ['脏', '污渍', 'dirty']):
            return '脏鸡蛋'
        elif any(word in content_lower for word in ['坏', '变质', 'rotten']):
            return '坏鸡蛋'
        else:
            return '未知类型'

    def _check_if_normal(self, content):
        """检查鸡蛋是否正常"""
        content_lower = content.lower()
        abnormal_keywords = ['破壳', '裂纹', '脏', '污渍', '坏', '变质', '异常', '问题']
        return not any(keyword in content_lower for keyword in abnormal_keywords)

