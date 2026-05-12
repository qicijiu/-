import json

from PySide6.QtWidgets import QDialog, QFormLayout, QLineEdit, QGroupBox, QComboBox, QTextEdit, QDialogButtonBox, \
    QMessageBox, QVBoxLayout

from 蛋无虚发.ApiConfigManager import ApiConfigManager

class ApiConfigDialog(QDialog):
    """API配置对话框"""

    def __init__(self, parent=None, current_config=None):
        super().__init__(parent)
        self.config_manager = ApiConfigManager()
        self.current_config = current_config or self.config_manager.load_config()
        self.setWindowTitle("API配置")
        self.setFixedSize(600, 600)  # 增加窗口大小以容纳更多选项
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
            "Google-Gemini",
            "Baidu-Wenxin",
            "自定义API"
        ])
        self.provider_combo.currentTextChanged.connect(self.on_provider_changed)
        provider_layout.addRow("选择提供商:", self.provider_combo)

        # API配置
        config_group = QGroupBox("基础配置")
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

        # 自定义API配置
        self.custom_group = QGroupBox("自定义API配置")
        custom_layout = QFormLayout(self.custom_group)

        self.request_method_combo = QComboBox()
        self.request_method_combo.addItems(["POST", "GET"])
        custom_layout.addRow("请求方法:", self.request_method_combo)

        self.image_format_combo = QComboBox()
        self.image_format_combo.addItems(["base64", "url"])
        custom_layout.addRow("图像格式:", self.image_format_combo)

        self.response_path_input = QLineEdit()
        self.response_path_input.setPlaceholderText("例如: choices[0].message.content")
        custom_layout.addRow("响应路径:", self.response_path_input)

        # 自定义请求头
        self.custom_headers_input = QTextEdit()
        self.custom_headers_input.setPlaceholderText(
            "输入自定义请求头JSON，例如：\n{\n  \"X-Custom-Header\": \"value\"\n}")
        self.custom_headers_input.setMaximumHeight(80)
        custom_layout.addRow("自定义请求头:", self.custom_headers_input)

        # 自定义请求载荷
        self.custom_payload_input = QTextEdit()
        self.custom_payload_input.setPlaceholderText(
            "输入自定义请求载荷JSON，例如：\n{\n  \"temperature\": 0.7,\n  \"top_p\": 0.9\n}")
        self.custom_payload_input.setMaximumHeight(120)
        custom_layout.addRow("自定义载荷:", self.custom_payload_input)

        # 按钮
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        layout.addWidget(provider_group)
        layout.addWidget(config_group)
        layout.addWidget(advanced_group)
        layout.addWidget(self.custom_group)
        layout.addWidget(button_box)

        self.setLayout(layout)
        self.load_current_config()

        # 初始隐藏自定义配置
        self.toggle_custom_config(False)

    def on_provider_changed(self, provider):
        """根据选择的提供商自动填充配置"""
        presets = {
            "Qwen-VL-Plus (默认)": {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                "model": "qwen-vl-plus",  # 支持图像的多模态模型
                "timeout": 30,
                "max_tokens": 500
            },
            "OpenAI": {
                "base_url": "https://api.openai.com/v1/chat/completions",
                "model": "gpt-4-vision-preview",  # 专门支持视觉的模型
                "timeout": 30,
                "max_tokens": 500
            },
            "Google-Gemini": {
                "base_url": "https://generativelanguage.googleapis.com/v1beta/models/",
                "model": "gemini-pro-vision",  # 支持视觉的Gemini模型
                "timeout": 30,
                "max_tokens": 500
            },
            "Baidu-Wenxin": {
                "base_url": "https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat/",
                "model": "ernie-vilg-v2",  # 文心一言视觉模型
                "timeout": 30,
                "max_tokens": 500
            },
            "自定义API": {
                "base_url": "",
                "model": "",
                "timeout": 30,
                "max_tokens": 500,
                "request_method": "POST",
                "image_format": "base64",
                "response_path": "choices[0].message.content"
            }
        }

        preset = presets.get(provider, {})
        self.base_url_input.setText(preset.get("base_url", ""))
        self.model_input.setText(preset.get("model", ""))
        self.timeout_input.setText(str(preset.get("timeout", 30)))
        self.max_tokens_input.setText(str(preset.get("max_tokens", 500)))

        # 设置自定义API配置
        if provider == "自定义API":
            self.request_method_combo.setCurrentText(preset.get("request_method", "POST"))
            self.image_format_combo.setCurrentText(preset.get("image_format", "base64"))
            self.response_path_input.setText(preset.get("response_path", "choices[0].message.content"))
            self.toggle_custom_config(True)
        else:
            self.toggle_custom_config(False)

        # 根据提供商显示模型说明
        self.show_model_description(provider)

    def show_model_description(self, provider):
        """显示模型说明"""
        descriptions = {
            "Qwen-VL-Plus (默认)": "通义千问多模态模型，专门支持图像理解",
            "OpenAI": "GPT-4 Vision Preview，OpenAI的视觉模型",
            "Google-Gemini": "Gemini Pro Vision，Google的多模态模型",
            "Baidu-Wenxin": "文心一言视觉模型，支持图像分析",
            "自定义API": "请确保您的自定义模型支持图像输入"
        }

        description = descriptions.get(provider, "")
        if hasattr(self, 'model_description_label'):
            self.model_description_label.setText(description)
    def toggle_custom_config(self, show):
        """显示或隐藏自定义配置"""
        self.custom_group.setVisible(show)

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

            # 加载自定义配置
            self.request_method_combo.setCurrentText(self.current_config.get('request_method', 'POST'))
            self.image_format_combo.setCurrentText(self.current_config.get('image_format', 'base64'))
            self.response_path_input.setText(self.current_config.get('response_path', 'choices[0].message.content'))

            # 加载自定义headers和payload
            custom_headers = self.current_config.get('custom_headers')
            if custom_headers:
                self.custom_headers_input.setPlainText(json.dumps(custom_headers, indent=2, ensure_ascii=False))

            custom_payload = self.current_config.get('custom_payload')
            if custom_payload:
                self.custom_payload_input.setPlainText(json.dumps(custom_payload, indent=2, ensure_ascii=False))

    def get_config(self):
        """获取配置"""
        config = {
            'provider': self._get_provider_name(),
            'api_key': self.api_key_input.text().strip(),
            'base_url': self.base_url_input.text().strip(),
            'model': self.model_input.text().strip(),
            'timeout': int(self.timeout_input.text() or 30),
            'max_tokens': int(self.max_tokens_input.text() or 500)
        }

        # 添加自定义API配置
        if config['provider'] == 'Custom-API':
            config.update({
                'request_method': self.request_method_combo.currentText(),
                'image_format': self.image_format_combo.currentText(),
                'response_path': self.response_path_input.text().strip()
            })

            # 解析自定义headers
            custom_headers_text = self.custom_headers_input.toPlainText().strip()
            if custom_headers_text:
                try:
                    config['custom_headers'] = json.loads(custom_headers_text)
                except json.JSONDecodeError:
                    raise ValueError("自定义请求头必须是有效的JSON格式")

            # 解析自定义payload
            custom_payload_text = self.custom_payload_input.toPlainText().strip()
            if custom_payload_text:
                try:
                    config['custom_payload'] = json.loads(custom_payload_text)
                except json.JSONDecodeError:
                    raise ValueError("自定义请求载荷必须是有效的JSON格式")

        return config

    def _get_provider_name(self):
        """获取提供商名称"""
        provider_map = {
            "Qwen-VL-Plus (默认)": "Qwen-VL-Plus",
            "OpenAI": "OpenAI",
            "Google-Gemini": "Google-Gemini",
            "Baidu-Wenxin": "Baidu-Wenxin",
            "自定义API": "Custom-API"
        }
        return provider_map.get(self.provider_combo.currentText(), "Qwen-VL-Plus")

    def accept(self):
        """验证并接受配置"""
        try:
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

        except ValueError as e:
            QMessageBox.warning(self, "警告", str(e))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"配置验证失败: {str(e)}")