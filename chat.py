# chat.py
import datetime
import requests
import json
import base64
import os
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QScrollArea, QFrame, QApplication
)
from PySide6.QtGui import QFont, QPalette, QColor
from PySide6.QtCore import Qt, QThread, Signal, QTimer

from ApiConfigManager import ApiConfigManager


class ChatBubble(QWidget):
    """聊天气泡组件"""

    def __init__(self, message, is_user=True, timestamp=None, parent=None):
        super().__init__(parent)
        self.message = message
        self.is_user = is_user
        self.timestamp = timestamp or datetime.datetime.now().strftime("%H:%M")
        self.init_ui()

    def init_ui(self):
        """初始化聊天气泡UI"""
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(2)

        # 消息内容
        message_label = QLabel(self.message)
        message_label.setWordWrap(True)
        message_label.setMaximumWidth(400)
        message_label.setStyleSheet(f"""
            QLabel {{
                background: {'#0078d4' if self.is_user else '#f0f0f0'};
                color: {'white' if self.is_user else 'black'};
                padding: 12px 16px;
                border-radius: 18px;
                border-bottom-{'right' if self.is_user else 'left'}-radius: 4px;
                font-size: 14px;
                font-family: Microsoft YaHei;
            }}
        """)

        # 时间戳
        time_label = QLabel(self.timestamp)
        time_label.setAlignment(Qt.AlignRight if self.is_user else Qt.AlignLeft)
        time_label.setStyleSheet("""
            QLabel {
                color: #999;
                font-size: 11px;
                padding: 2px 8px;
            }
        """)

        # 布局对齐
        bubble_layout = QHBoxLayout()
        if not self.is_user:
            bubble_layout.addStretch()

        bubble_layout.addWidget(message_label)

        if self.is_user:
            bubble_layout.addStretch()

        # 主布局
        layout.addLayout(bubble_layout)
        layout.addWidget(time_label)
        self.setLayout(layout)


class AIChatThread(QThread):
    """AI聊天线程"""
    response_received = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, user_message, config_manager=None, parent=None):
        super().__init__(parent)
        self.user_message = user_message
        self.config_manager = config_manager or ApiConfigManager()

    def run(self):
        try:
            # 使用真实API调用
            response = self.call_ai_api(self.user_message)
            self.response_received.emit(response)
        except Exception as e:
            self.error_occurred.emit(str(e))

    def call_ai_api(self, message):
        """调用真实AI API"""
        try:
            # 加载API配置
            config = self.config_manager.load_config()

            # 检查API配置
            if not config.get('api_key'):
                return "请先配置API密钥。点击'配置API'按钮设置您的API密钥。"

            if not config.get('base_url'):
                return "API基础URL未配置，请检查配置。"

            # 构建请求头
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config['api_key']}"
            }

            # 构建请求体
            payload = {
                "model": config.get('model', 'gpt-3.5-turbo'),
                "messages": [
                    {
                        "role": "system",
                        "content": """你是一个专业的鸡蛋检测系统助手。请根据用户的问题提供准确、专业的回答。

                        系统功能包括：
                        - 鸡蛋类型识别（棕色鸡蛋、白色鸡蛋）
                        - 鸡蛋缺陷检测（裂纹、污渍）
                        - 鸡蛋质量评估
                        - 鸡蛋存储建议
                        - 鸡蛋营养价值分析

                        请用中文回答，保持专业但友好的语气。如果用户询问与鸡蛋无关的问题，可以礼貌地引导到相关主题。"""
                    },
                    {
                        "role": "user",
                        "content": message
                    }
                ],
                "max_tokens": config.get('max_tokens', 500),
                "temperature": 0.7
            }

            # 发送请求
            response = requests.post(
                config['base_url'],
                headers=headers,
                json=payload,
                timeout=config.get('timeout', 30)
            )

            if response.status_code == 200:
                result = response.json()
                if 'choices' in result and len(result['choices']) > 0:
                    return result['choices'][0]['message']['content'].strip()
                else:
                    return "API返回格式异常，无法解析回复。"
            elif response.status_code == 401:
                return "API密钥无效或已过期，请检查并重新配置。"
            elif response.status_code == 429:
                return "请求过于频繁，请稍后重试。"
            elif response.status_code == 403:
                return "API访问被拒绝，请检查账户状态和余额。"
            else:
                return f"API调用失败: {response.status_code} - {response.text}"

        except requests.exceptions.Timeout:
            return "请求超时，请检查网络连接后重试。"
        except requests.exceptions.ConnectionError:
            return "网络连接错误，请检查网络连接。"
        except Exception as e:
            return f"API调用异常: {str(e)}"


class ImageAnalysisThread(QThread):
    """图片分析线程"""
    analysis_complete = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, image_path, config_manager=None, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.config_manager = config_manager or ApiConfigManager()

    def run(self):
        try:
            result = self.analyze_image(self.image_path)
            self.analysis_complete.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))

    def analyze_image(self, image_path):
        """分析图片内容"""
        try:
            # 加载API配置
            config = self.config_manager.load_config()

            # 检查API配置
            if not config.get('api_key'):
                return "请先配置API密钥。"

            if not os.path.exists(image_path):
                return f"图片文件不存在: {image_path}"

            # 读取并编码图片
            with open(image_path, "rb") as image_file:
                base64_image = base64.b64encode(image_file.read()).decode('utf-8')

            # 构建请求头
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config['api_key']}"
            }

            # 构建请求体（支持多模态的模型）
            payload = {
                "model": config.get('model', 'gpt-4-vision-preview'),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "image": f"data:image/jpeg;base64,{base64_image}"
                            },
                            {
                                "type": "text",
                                "text": """请详细分析这张图片中的鸡蛋，包括：
                                1. 鸡蛋的类型（棕色/白色）
                                2. 鸡蛋的状态（正常/裂纹/污渍）
                                3. 鸡蛋的新鲜度评估
                                4. 使用建议

                                请用专业但易懂的语言回答。"""
                            }
                        ]
                    }
                ],
                "max_tokens": config.get('max_tokens', 1000)
            }

            # 发送请求
            response = requests.post(
                config['base_url'],
                headers=headers,
                json=payload,
                timeout=config.get('timeout', 30)
            )

            if response.status_code == 200:
                result = response.json()
                if 'choices' in result and len(result['choices']) > 0:
                    return result['choices'][0]['message']['content'].strip()
                else:
                    return "图片分析完成，但无法解析详细结果。"
            else:
                return f"图片分析失败: {response.status_code} - {response.text}"

        except Exception as e:
            return f"图片分析异常: {str(e)}"


class ChatDialog(QWidget):
    """聊天对话框容器"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.messages = []
        self.config_manager = ApiConfigManager()
        self.current_image_path = None
        self.init_ui()

    def init_ui(self):
        """初始化聊天对话框UI"""
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 聊天消息区域
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background: white;
            }
            QScrollBar:vertical {
                background: #f0f0f0;
                width: 10px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #c0c0c0;
                border-radius: 5px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #a0a0a0;
            }
        """)

        self.chat_container = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setAlignment(Qt.AlignTop)
        self.chat_layout.setSpacing(5)
        self.chat_layout.setContentsMargins(10, 10, 10, 10)

        self.scroll_area.setWidget(self.chat_container)
        layout.addWidget(self.scroll_area)

        # 输入区域
        input_widget = QWidget()
        input_widget.setStyleSheet("""
            QWidget {
                background: #f8f8f8;
                border-top: 1px solid #e0e0e0;
                padding: 10px;
            }
        """)
        input_layout = QHBoxLayout(input_widget)

        self.input_field = QTextEdit()
        self.input_field.setMaximumHeight(60)
        self.input_field.setPlaceholderText("输入您关于鸡蛋检测的问题...")
        self.input_field.setStyleSheet("""
            QTextEdit {
                border: 1px solid #ddd;
                border-radius: 20px;
                padding: 8px 16px;
                font-size: 14px;
                font-family: Microsoft YaHei;
                background: white;
            }
            QTextEdit:focus {
                border-color: #0078d4;
            }
        """)

        self.send_btn = QPushButton("发送")
        self.send_btn.setFixedSize(60, 40)
        self.send_btn.setStyleSheet("""
            QPushButton {
                background: #0078d4;
                color: white;
                border: none;
                border-radius: 20px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background: #106ebe;
            }
            QPushButton:pressed {
                background: #005a9e;
            }
            QPushButton:disabled {
                background: #ccc;
                color: #666;
            }
        """)
        self.send_btn.clicked.connect(self.send_message)

        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.send_btn)

        layout.addWidget(input_widget)
        self.setLayout(layout)

        # 添加欢迎消息
        self.add_message(
            "欢迎使用智能鸡蛋检测系统！我是您的AI助手，可以帮您：\n• 分析鸡蛋图片\n• 解答鸡蛋相关问题\n• 提供存储建议\n• 评估鸡蛋品质\n\n请先配置API密钥，然后开始使用。",
            False)

    def set_image_path(self, image_path):
        """设置当前图片路径"""
        self.current_image_path = image_path
        if image_path:
            self.add_message(f"已加载图片: {os.path.basename(image_path)}", False)
            self.add_message("您可以说'分析这张图片'来对图片进行详细分析。", False)

    def add_message(self, message, is_user=True):
        """添加消息到聊天框"""
        bubble = ChatBubble(message, is_user)
        self.chat_layout.addWidget(bubble)
        self.messages.append({
            'message': message,
            'is_user': is_user,
            'timestamp': bubble.timestamp
        })

        # 滚动到底部
        QTimer.singleShot(50, self.scroll_to_bottom)

    def send_message(self):
        """发送消息"""
        message = self.input_field.toPlainText().strip()
        if message:
            self.add_message(message, True)
            self.input_field.clear()

            # 禁用发送按钮直到收到回复
            self.send_btn.setEnabled(False)
            self.send_btn.setText("思考中...")

            # 显示思考中的消息
            thinking_bubble = ChatBubble("正在思考...", False)
            self.thinking_message = thinking_bubble
            self.chat_layout.addWidget(thinking_bubble)
            QTimer.singleShot(50, self.scroll_to_bottom)

            # 检查是否需要图片分析
            if self.current_image_path and any(keyword in message.lower() for keyword in
                                               ['分析图片', '分析图像', '识别图片', '这是什么', '分析这张']):
                self.analyze_current_image()
            else:
                # 启动AI聊天线程
                self.chat_thread = AIChatThread(message, self.config_manager)
                self.chat_thread.response_received.connect(self.on_ai_response)
                self.chat_thread.error_occurred.connect(self.on_ai_error)
                self.chat_thread.start()

    def analyze_current_image(self):
        """分析当前图片"""
        if not self.current_image_path:
            self.on_ai_response("请先上传图片再进行图片分析。")
            return

        # 启动图片分析线程
        self.analysis_thread = ImageAnalysisThread(self.current_image_path, self.config_manager)
        self.analysis_thread.analysis_complete.connect(self.on_ai_response)
        self.analysis_thread.error_occurred.connect(self.on_ai_error)
        self.analysis_thread.start()

    def on_ai_response(self, response):
        """收到AI回复"""
        # 移除思考中的消息
        if hasattr(self, 'thinking_message'):
            self.thinking_message.deleteLater()

        # 添加AI回复
        self.add_message(response, False)

        # 重新启用发送按钮
        self.send_btn.setEnabled(True)
        self.send_btn.setText("发送")

    def on_ai_error(self, error_msg):
        """AI回复错误"""
        # 移除思考中的消息
        if hasattr(self, 'thinking_message'):
            self.thinking_message.deleteLater()

        # 添加错误消息
        self.add_message(f"抱歉，出现错误: {error_msg}", False)

        # 重新启用发送按钮
        self.send_btn.setEnabled(True)
        self.send_btn.setText("发送")

    def scroll_to_bottom(self):
        """滚动到底部"""
        scrollbar = self.scroll_area.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())


# 测试代码
if __name__ == "__main__":
    app = QApplication([])

    # 创建测试窗口
    window = QWidget()
    window.setWindowTitle("聊天对话框测试")
    window.setGeometry(200, 100, 400, 600)

    layout = QVBoxLayout(window)

    # 创建聊天对话框
    chat_dialog = ChatDialog()
    layout.addWidget(chat_dialog)

    window.show()
    app.exec()