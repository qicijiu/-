import requests
import requests
import base64
import os
from MultiModalModel import MultiModalModel

class QwenEggTypeModel(MultiModalModel):
    """通义千问多模态模型"""

    def __init__(self, config=None):
        super().__init__()
        self.config.update({
            'provider': 'Qwen-VL-Plus',
            'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
            'model': 'qwen-vl-plus',
            'timeout': 30,
            'max_tokens': 2000
        })
        # 如果提供了配置，更新它
        if config:
            self.config.update(config)

    def update_config(self, new_config):
        """更新模型配置"""
        self.config.update(new_config)

    def validate_model_config(self):
        """验证模型配置"""
        if not self.config.get('api_key'):
            raise Exception("API密钥未配置，请先在设置中配置API密钥")
        if not self.config.get('base_url'):
            raise Exception("API基础URL未配置")
        if not self.config.get('model'):
            raise Exception("模型名称未配置")

    def encode_image_to_base64(self, image_path):
        """将图像编码为base64"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            raise Exception(f"图像编码失败: {str(e)}")

    def recognize_image(self, image_path):
        """识别鸡蛋类型"""
        try:
            self.validate_model_config()
            base64_image = self.encode_image_to_base64(image_path)

            prompt = self._build_egg_recognition_prompt()

            response = self._call_vision_api(prompt, base64_image)
            content = response['choices'][0]['message']['content']

            return content  # 返回原始内容
        except Exception as e:
            raise Exception(f"识别失败: {str(e)}")

    def _build_egg_recognition_prompt(self):
        """构建鸡蛋识别专用提示词"""
        return """请仔细分析这张鸡蛋图片，识别鸡蛋的类型和状态。必须从以下6种类型中选择一种：

可选的鸡蛋类型：
1. brown-egg - 正常棕色鸡蛋：完整的棕色鸡蛋，无裂纹无污渍
2. brown-egg-crack - 裂纹棕色鸡蛋：棕色鸡蛋表面有明显裂纹
3. brown-egg-dirty - 污渍棕色鸡蛋：棕色鸡蛋表面有污渍或斑点
4. white-egg - 正常白色鸡蛋：完整的白色鸡蛋，无裂纹无污渍  
5. white-egg-crack - 裂纹白色鸡蛋：白色鸡蛋表面有明显裂纹
6. white-egg-dirty - 污渍白色鸡蛋：白色鸡蛋表面有污渍或斑点

请按以下格式回复：
鸡蛋类型: [从上述6种类型中选择一种]
分析理由: [简要说明判断依据]
状态评估: [正常/异常]
详细分析：[根据图片特征，详细说明鸡蛋的类型和状态]
请严格只从上述6种类型中选择，不要创造新的类型。"""

    def process_image_with_instruction(self, image_path, processing_instruction):
        """根据指令处理图像"""
        try:
            self.validate_model_config()
            base64_image = self.encode_image_to_base64(image_path)
            prompt = self._build_processing_prompt(processing_instruction)

            response = self._call_vision_api(prompt, base64_image)
            content = response['choices'][0]['message']['content']

            return {
                'processing_description': content,
                'raw_result': content
            }
        except Exception as e:
            raise Exception(f"图像处理失败: {str(e)}")

    def _build_processing_prompt(self, processing_instruction):
        """构建处理提示词"""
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
            processing_instruction,
            processing_instruction
        )

        return f"请分析这张鸡蛋图片，并按照以下要求进行处理：\n\n{instruction_text}\n\n请详细描述处理后的效果，并说明处理过程。"

    def _call_vision_api(self, prompt, base64_image):
        """调用通义千问视觉API"""
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.config["api_key"]}'
        }

        # 调试信息
        print(f"API配置: {self.config.get('provider')}")
        print(f"使用API密钥: {self.config['api_key'][:10]}...")
        print(f"请求URL: {self.config['base_url']}")

        payload = {
            'model': self.config['model'],
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': prompt},
                        {
                            'type': 'image_url',
                            'image_url': {'url': f'data:image/jpeg;base64,{base64_image}'}
                        }
                    ]
                }
            ],
            'max_tokens': self.config.get('max_tokens', 2000)
        }

        try:
            response = requests.post(
                self.config['base_url'],
                headers=headers,
                json=payload,
                timeout=self.config.get('timeout', 30)
            )

            if response.status_code == 200:
                return response.json()
            else:
                error_msg = f"API请求失败: {response.status_code} - {response.text}"
                raise Exception(error_msg)
        except requests.exceptions.RequestException as e:
            raise Exception(f"网络请求失败: {str(e)}")

    def _parse_recognition_result(self, content):
        """解析识别结果 - 保持向后兼容"""
        return content

    def _parse_processing_result(self, content, processing_instruction):
        """解析处理结果 - 保持向后兼容"""
        return {
            'processing_description': content,
            'raw_result': content
        }

class OpenAIModel(MultiModalModel):
    """OpenAI多模态模型"""

    def __init__(self, config=None):
        super().__init__()
        self.config.update({
            'provider': 'OpenAI',
            'base_url': 'https://api.openai.com/v1/chat/completions',
            'model': 'gpt-4-vision-preview',
            'timeout': 30,
            'max_tokens': 2000
        })
        if config:
            self.config.update(config)

    def update_config(self, new_config):
        """更新模型配置"""
        self.config.update(new_config)

    def validate_model_config(self):
        """验证模型配置"""
        if not self.config.get('api_key'):
            raise Exception("API密钥未配置")
        if not self.config.get('base_url'):
            raise Exception("API基础URL未配置")
        if not self.config.get('model'):
            raise Exception("模型名称未配置")

    def encode_image_to_base64(self, image_path):
        """将图像编码为base64"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            raise Exception(f"图像编码失败: {str(e)}")

    def recognize_egg_type(self, image_path):
        """识别鸡蛋类型"""
        try:
            self.validate_model_config()
            base64_image = self.encode_image_to_base64(image_path)

            prompt = """Please carefully analyze the eggs in this image and answer in Chinese:
            1. What type of eggs are in the picture?
            2. What are the appearance characteristics?
            3. Are the eggs normal? If abnormal, describe the problems.
            4. Provide detailed analysis.

            Answer in Chinese with clear format."""

            response = self._call_vision_api(prompt, base64_image)
            content = response['choices'][0]['message']['content']

            return content
        except Exception as e:
            raise Exception(f"识别失败: {str(e)}")

    def process_image_with_instruction(self, image_path, processing_instruction):
        """根据指令处理图像"""
        try:
            self.validate_model_config()
            base64_image = self.encode_image_to_base64(image_path)
            prompt = self._build_processing_prompt(processing_instruction)

            response = self._call_vision_api(prompt, base64_image)
            content = response['choices'][0]['message']['content']

            return {
                'processing_description': content,
                'raw_result': content
            }
        except Exception as e:
            raise Exception(f"图像处理失败: {str(e)}")

    def _build_processing_prompt(self, processing_instruction):
        """构建处理提示词"""
        processing_prompts = {
            "背景移除": "请移除图片背景，只保留鸡蛋主体",
            "增强对比度": "请增强图片的对比度",
            "调整亮度": "请调整图片的亮度",
            "色彩增强": "请增强图片的色彩饱和度",
            "锐化处理": "请对图片进行锐化处理",
            "降噪处理": "请对图片进行降噪处理",
            "黑白效果": "请将图片转换为黑白效果",
            "复古效果": "请为图片添加复古滤镜效果",
            "细节增强": "请增强图片的细节表现力",
            "自动优化": "请对图片进行全面的自动优化处理"
        }

        instruction_text = processing_prompts.get(
            processing_instruction,
            processing_instruction
        )

        return f"Please process this egg image according to: {instruction_text}. Answer in Chinese."

    def _call_vision_api(self, prompt, base64_image):
        """调用OpenAI视觉API"""
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.config["api_key"]}'
        }

        payload = {
            'model': self.config['model'],
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': prompt},
                        {
                            'type': 'image_url',
                            'image_url': {'url': f'data:image/jpeg;base64,{base64_image}'}
                        }
                    ]
                }
            ],
            'max_tokens': self.config.get('max_tokens', 2000)
        }

        try:
            response = requests.post(
                self.config['base_url'],
                headers=headers,
                json=payload,
                timeout=self.config.get('timeout', 30)
            )

            if response.status_code == 200:
                return response.json()
            else:
                error_msg = f"API请求失败: {response.status_code} - {response.text}"
                raise Exception(error_msg)
        except requests.exceptions.RequestException as e:
            raise Exception(f"网络请求失败: {str(e)}")

    def _parse_recognition_result(self, content):
        """解析识别结果"""
        return content

    def _parse_processing_result(self, content, processing_instruction):
        """解析处理结果"""
        return {
            'processing_description': content,
            'raw_result': content
        }

class CustomAPIModel(MultiModalModel):
    """自定义API模型"""

    def __init__(self, config=None):
        super().__init__()
        self.config.update({
            'provider': 'Custom-API',
            'base_url': '',
            'model': '',
            'request_method': 'POST',
            'image_format': 'base64',
            'response_path': 'choices[0].message.content',
            'timeout': 30,
            'max_tokens': 2000
        })
        if config:
            self.config.update(config)

    def update_config(self, new_config):
        """更新模型配置"""
        self.config.update(new_config)

    def validate_model_config(self):
        """验证模型配置"""
        if not self.config.get('api_key'):
            raise Exception("API密钥未配置")
        if not self.config.get('base_url'):
            raise Exception("API基础URL未配置")
        if not self.config.get('model'):
            raise Exception("模型名称未配置")

    def encode_image_to_base64(self, image_path):
        """将图像编码为base64"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            raise Exception(f"图像编码失败: {str(e)}")

    def recognize_egg_type(self, image_path):
        """识别鸡蛋类型"""
        try:
            base64_image = self.encode_image_to_base64(image_path)
            prompt = """请分析图片中的鸡蛋类型和状态"""
            response = self._call_custom_api(prompt, base64_image)
            content = self._extract_response_content(response)
            return content
        except Exception as e:
            raise Exception(f"识别失败: {str(e)}")

    def process_image_with_instruction(self, image_path, processing_instruction):
        """根据指令处理图像"""
        try:
            base64_image = self.encode_image_to_base64(image_path)
            prompt = self._build_processing_prompt(processing_instruction)
            response = self._call_custom_api(prompt, base64_image)
            content = self._extract_response_content(response)
            return {
                'processing_description': content,
                'raw_result': content
            }
        except Exception as e:
            raise Exception(f"图像处理失败: {str(e)}")

    def _build_processing_prompt(self, processing_instruction):
        """构建处理提示词"""
        return f"请处理这张图片：{processing_instruction}"

    def _call_custom_api(self, prompt, base64_image):
        """调用自定义API"""
        headers = {'Content-Type': 'application/json'}
        if self.config.get('custom_headers'):
            headers.update(self.config['custom_headers'])

        if self.config.get('custom_payload'):
            payload = self.config['custom_payload']
        else:
            payload = self._build_standard_payload(prompt, base64_image)

        method = self.config.get('request_method', 'POST').upper()

        try:
            if method == 'POST':
                response = requests.post(
                    self.config['base_url'],
                    headers=headers,
                    json=payload,
                    timeout=self.config.get('timeout', 30)
                )
            elif method == 'GET':
                response = requests.get(
                    self.config['base_url'],
                    headers=headers,
                    params=payload,
                    timeout=self.config.get('timeout', 30)
                )
            else:
                raise Exception(f"不支持的请求方法: {method}")

            if response.status_code == 200:
                return response.json()
            else:
                error_msg = f"API请求失败: {response.status_code} - {response.text}"
                raise Exception(error_msg)
        except requests.exceptions.RequestException as e:
            raise Exception(f"网络请求失败: {str(e)}")

    def _build_standard_payload(self, prompt, base64_image):
        """构建标准payload"""
        return {
            'model': self.config['model'],
            'messages': [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': prompt},
                        {
                            'type': 'image_url',
                            'image_url': {'url': f'data:image/jpeg;base64,{base64_image}'}
                        }
                    ]
                }
            ],
            'max_tokens': self.config.get('max_tokens', 2000)
        }

    def _extract_response_content(self, response):
        """从响应中提取内容"""
        response_path = self.config.get('response_path', 'choices[0].message.content')
        try:
            parts = response_path.split('.')
            current = response
            for part in parts:
                if '[' in part and ']' in part:
                    key = part.split('[')[0]
                    index = int(part.split('[')[1].split(']')[0])
                    current = current[key][index]
                else:
                    current = current[part]
            return str(current)
        except Exception:
            return str(response)

    def _parse_recognition_result(self, content):
        """解析识别结果"""
        return content

    def _parse_processing_result(self, content, processing_instruction):
        """解析处理结果"""
        return {
            'processing_description': content,
            'raw_result': content
        }

class ModelFactory:
    """模型工厂类"""

    @staticmethod
    def create_model(provider, config=None):
        """创建模型实例"""
        models = {
            'Qwen-VL-Plus': QwenEggTypeModel,
            'OpenAI': OpenAIModel,
            'Custom-API': CustomAPIModel
        }

        model_class = models.get(provider)
        if model_class:
            return model_class(config)
        else:
            raise ValueError(f"不支持的模型提供商: {provider}")