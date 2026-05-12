import datetime
import requests
import json
from ultralytics import YOLO
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QTableWidget, QTableWidgetItem,
    QProgressBar, QDialog, QHeaderView, QLineEdit, QMessageBox, QComboBox,
    QSizePolicy, QScrollArea, QGridLayout, QCheckBox, QFrame, QTextEdit,
    QGroupBox, QFormLayout, QDialogButtonBox, QScrollBar
)
from PySide6.QtGui import (
    QPixmap, QFont
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QSize, QTimer
)
from chat import ApiConfigManager


# --------------------------- AI聊天线程 ---------------------------
class AIChatThread(QThread):
    """AI聊天线程"""
    finished = Signal(str)  # 成功信号，传递回复内容
    error_occurred = Signal(str)  # 错误信号，传递错误信息

    def __init__(self, user_message, api_config, chat_history=None):
        super().__init__()
        self.user_message = user_message
        self.api_config = api_config
        self.chat_history = chat_history or []

    def run(self):
        try:
            response = self.call_ai_api()
            self.finished.emit(response)
        except Exception as e:
            self.error_occurred.emit(str(e))

    def call_ai_api(self):
        """调用AI API"""
        provider = self.api_config.get('provider', 'Qwen-VL-Plus (默认)')
        api_key = self.api_config.get('api_key', '')
        base_url = self.api_config.get('base_url', '')
        model = self.api_config.get('model', 'qwen-vl-plus')
        timeout = self.api_config.get('timeout', 30)
        max_tokens = self.api_config.get('max_tokens', 500)

        if not api_key:
            raise Exception("API密钥未配置")

        headers = {
            "Content-Type": "application/json"
        }

        # 根据不同的提供商设置不同的请求格式
        if "dashscope" in base_url or "Qwen" in provider:
            # 通义千问格式
            headers["Authorization"] = f"Bearer {api_key}"
            return self.call_qwen_api(headers, model, timeout, max_tokens)
        elif "openai" in base_url or "OpenAI" in provider:
            # OpenAI格式
            headers["Authorization"] = f"Bearer {api_key}"
            return self.call_openai_api(headers, base_url, model, timeout, max_tokens)
        else:
            # 通用API格式
            headers["Authorization"] = f"Bearer {api_key}"
            return self.call_generic_api(headers, base_url, model, timeout, max_tokens)

    def call_qwen_api(self, headers, model, timeout, max_tokens):
        """调用通义千问API"""
        url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

        # 构建对话历史
        messages = []
        for msg in self.chat_history[-6:]:  # 只保留最近6条历史记录
            role = "user" if msg.get('is_user') else "assistant"
            messages.append({
                "role": role,
                "content": msg.get('content', '')
            })

        # 添加当前用户消息
        messages.append({
            "role": "user",
            "content": self.user_message
        })

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False
        }

        response = requests.post(url, headers=headers, json=payload, timeout=timeout)

        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            raise Exception(f"API请求失败: {response.status_code} - {response.text}")

    def call_openai_api(self, headers, base_url, model, timeout, max_tokens):
        """调用OpenAI兼容API"""
        url = f"{base_url.rstrip('/')}/chat/completions"

        # 构建对话历史
        messages = []
        for msg in self.chat_history[-6:]:  # 只保留最近6条历史记录
            role = "user" if msg.get('is_user') else "assistant"
            messages.append({
                "role": role,
                "content": msg.get('content', '')
            })

        # 添加当前用户消息
        messages.append({
            "role": "user",
            "content": self.user_message
        })

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False
        }

        response = requests.post(url, headers=headers, json=payload, timeout=timeout)

        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            raise Exception(f"API请求失败: {response.status_code} - {response.text}")

    def call_generic_api(self, headers, base_url, model, timeout, max_tokens):
        """调用通用API"""
        url = base_url

        # 构建对话历史
        messages = []
        for msg in self.chat_history[-6:]:  # 只保留最近6条历史记录
            role = "user" if msg.get('is_user') else "assistant"
            messages.append({
                "role": role,
                "content": msg.get('content', '')
            })

        # 添加当前用户消息
        messages.append({
            "role": "user",
            "content": self.user_message
        })

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False
        }

        response = requests.post(url, headers=headers, json=payload, timeout=timeout)

        if response.status_code == 200:
            result = response.json()
            # 尝试不同的响应格式
            if 'choices' in result and len(result['choices']) > 0:
                return result['choices'][0]['message']['content']
            elif 'output' in result and 'choices' in result['output']:
                return result['output']['choices'][0]['message']['content']
            else:
                return str(result)
        else:
            raise Exception(f"API请求失败: {response.status_code} - {response.text}")


# --------------------------- 文字聊天标签页 ---------------------------
class ChatTab(QWidget):
    """文字输入对答聊天框标签页"""

    def __init__(self, sidebar, announcer, current_user, parent=None):
        super().__init__(parent)
        self.sidebar = sidebar
        self.announcer = announcer
        self.current_user = current_user
        self.config_manager = ApiConfigManager()
        self.chat_history = []  # 存储聊天历史
        self.init_ui()
        self.load_chat_history()

    def init_ui(self):
        """初始化UI"""
        main_layout = QVBoxLayout()
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # 标题
        title = QLabel("💬 智能对话助手")
        title.setFont(QFont("Microsoft YaHei", 24, QFont.Bold))
        title.setStyleSheet("color: #7e57c2; margin-bottom: 10px;")
        title.setAlignment(Qt.AlignCenter)

        subtitle = QLabel("与AI助手进行文字对话交流")
        subtitle.setFont(QFont("Microsoft YaHei", 14))
        subtitle.setStyleSheet("color: #666; margin-bottom: 20px;")
        subtitle.setAlignment(Qt.AlignCenter)

        # API状态显示
        api_status_layout = QHBoxLayout()
        self.api_status_label = QLabel("🔴 API未配置")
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

        api_status_layout.addWidget(self.api_status_label)
        api_status_layout.addWidget(config_btn)
        api_status_layout.addStretch()

        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)
        main_layout.addLayout(api_status_layout)

        # 聊天记录区域 - 使用滚动区域包装
        chat_group = QGroupBox("💭 对话记录")
        chat_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 16px;
                border: 2px solid #7e57c2;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: #f3e5f5;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #5e35b1;
            }
        """)
        chat_layout = QVBoxLayout(chat_group)

        # 创建外部滚动区域
        chat_scroll_area = QScrollArea()
        chat_scroll_area.setWidgetResizable(True)
        chat_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        chat_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        chat_scroll_area.setStyleSheet("""
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollBar:vertical {
                background: #f0f0f0;
                width: 15px;
                margin: 2px;
                border-radius: 7px;
            }
            QScrollBar::handle:vertical {
                background: #7e57c2;
                border-radius: 7px;
                min-height: 30px;
            }
            QScrollBar::handle:vertical:hover {
                background: #5e35b1;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
            }
        """)

        # 聊天内容容器
        chat_content_widget = QWidget()
        chat_content_layout = QVBoxLayout(chat_content_widget)
        chat_content_layout.setContentsMargins(5, 5, 5, 5)

        # 聊天记录显示区域
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setMinimumHeight(350)
        self.chat_display.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.chat_display.setStyleSheet("""
            QTextEdit {
                border: 1px solid #ba68c8;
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

        chat_content_layout.addWidget(self.chat_display)
        chat_scroll_area.setWidget(chat_content_widget)
        chat_layout.addWidget(chat_scroll_area)

        main_layout.addWidget(chat_group)

        # 输入区域
        input_group = QGroupBox("📝 输入消息")
        input_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 2px solid #26a69a;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background: #e0f2f1;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #00796b;
            }
        """)
        input_layout = QVBoxLayout(input_group)

        # 输入框和按钮布局
        input_button_layout = QHBoxLayout()

        self.message_input = QTextEdit()
        self.message_input.setMaximumHeight(80)
        self.message_input.setPlaceholderText("请输入您的问题或消息...")
        self.message_input.setStyleSheet("""
            QTextEdit {
                border: 1px solid #26a69a;
                border-radius: 8px;
                padding: 10px;
                font-size: 14px;
                font-family: "Microsoft YaHei";
                background: white;
            }
        """)

        # 按钮容器
        button_container = QWidget()
        button_layout = QVBoxLayout(button_container)
        button_layout.setSpacing(10)

        # 发送按钮
        self.send_btn = QPushButton("发送")
        self.send_btn.setMinimumHeight(40)
        self.send_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #26a69a, stop:1 #00796b);
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4db6ac, stop:1 #26a69a);
            }
            QPushButton:disabled {
                background: #cccccc;
            }
        """)
        self.send_btn.clicked.connect(self.send_message)

        # 清空按钮
        self.clear_btn = QPushButton("清空")
        self.clear_btn.setMinimumHeight(40)
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #ef5350, stop:1 #d32f2f);
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #e57373, stop:1 #ef5350);
            }
        """)
        self.clear_btn.clicked.connect(self.clear_chat)

        button_layout.addWidget(self.send_btn)
        button_layout.addWidget(self.clear_btn)
        button_layout.addStretch()

        input_button_layout.addWidget(self.message_input)
        input_button_layout.addWidget(button_container)

        input_layout.addLayout(input_button_layout)
        main_layout.addWidget(input_group)

        self.setLayout(main_layout)

        # 连接回车键发送消息
        self.message_input.keyPressEvent = self.handle_key_press

        # 添加欢迎消息
        self.add_welcome_message()

        # 初始化API状态
        self.update_api_status()

    def handle_key_press(self, event):
        """处理键盘事件"""
        if event.key() == Qt.Key_Return and event.modifiers() == Qt.ControlModifier:
            # Ctrl+Enter 发送消息
            self.send_message()
        elif event.key() == Qt.Key_Return:
            # 普通回车键，插入换行
            self.message_input.insertPlainText("\n")
        else:
            # 其他按键使用默认处理
            QTextEdit.keyPressEvent(self.message_input, event)

    def configure_api(self):
        """配置API"""
        from APITab import ApiConfigDialog  # 导入API配置对话框
        current_config = self.config_manager.load_config()
        dialog = ApiConfigDialog(self, current_config)
        if dialog.exec() == QDialog.Accepted:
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
            self.api_status_label.setText("🔴 API未配置")
            self.api_status_label.setStyleSheet("""
                QLabel {
                    background: #fff3cd;
                    border: 1px solid #ffeaa7;
                    border-radius: 6px;
                    padding: 8px 12px;
                    color: #856404;
                }
            """)

    def add_welcome_message(self):
        """添加欢迎消息"""
        welcome_message = """
        <div style='font-family: "Microsoft YaHei";'>
            <h3 style='color: #7e57c2; text-align: center;'>🤖 欢迎使用智能对话助手</h3>
            <p style='color: #666;'>我是您的AI助手，可以帮您解答各种问题，包括：</p>
            <ul style='color: #666;'>
                <li>鸡蛋识别相关问题</li>
                <li>技术问题解答</li>
                <li>学习资料查询</li>
                <li>日常问题咨询</li>
            </ul>
            <p style='color: #666;'>请在下方输入您的问题，我会调用真实的AI API为您解答！</p>
            <p style='color: #999; font-size: 12px;'>提示：使用 Ctrl+Enter 快速发送消息</p>
        </div>
        """
        self.chat_display.setHtml(welcome_message)

    def send_message(self):
        """发送消息"""
        message = self.message_input.toPlainText().strip()
        if not message:
            QMessageBox.warning(self, "提示", "请输入消息内容")
            return

        # 检查API配置
        config = self.config_manager.load_config()
        if not config or not config.get('api_key'):
            QMessageBox.warning(self, "警告", "请先配置API密钥")
            return

        # 添加用户消息到聊天记录
        self.add_message_to_chat(message, is_user=True)

        # 清空输入框
        self.message_input.clear()

        # 使用真实API生成AI回复
        self.generate_ai_response_with_api(message)

    def add_message_to_chat(self, message, is_user=True):
        """添加消息到聊天记录"""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")

        if is_user:
            message_html = f"""
            <div style='margin: 10px 0; font-family: "Microsoft YaHei";'>
                <div style='background: #e3f2fd; border-radius: 15px; padding: 10px 15px; margin-left: 60px; border: 1px solid #bbdefb;'>
                    <div style='font-weight: bold; color: #1565c0;'>👤 您 ({timestamp})</div>
                    <div style='color: #333; margin-top: 5px; white-space: pre-wrap;'>{message}</div>
                </div>
            </div>
            """
        else:
            message_html = f"""
            <div style='margin: 10px 0; font-family: "Microsoft YaHei";'>
                <div style='background: #f3e5f5; border-radius: 15px; padding: 10px 15px; margin-right: 60px; border: 1px solid #e1bee7;'>
                    <div style='font-weight: bold; color: #7e57c2;'>🤖 AI助手 ({timestamp})</div>
                    <div style='color: #333; margin-top: 5px; white-space: pre-wrap;'>{message}</div>
                </div>
            </div>
            """

        # 保存到聊天历史
        self.save_to_chat_history(message, is_user)

        # 更新显示
        current_html = self.chat_display.toHtml()
        self.chat_display.setHtml(current_html + message_html)

        # 滚动到底部
        self.chat_display.verticalScrollBar().setValue(
            self.chat_display.verticalScrollBar().maximum()
        )

    def generate_ai_response_with_api(self, user_message):
        """使用真实API生成AI回复"""
        # 禁用发送按钮
        self.send_btn.setEnabled(False)
        self.send_btn.setText("AI思考中...")

        # 获取API配置
        api_config = self.config_manager.load_config()

        # 创建并启动AI聊天线程
        self.chat_thread = AIChatThread(user_message, api_config, self.chat_history)
        self.chat_thread.finished.connect(self.on_ai_response_received)
        self.chat_thread.error_occurred.connect(self.on_ai_response_error)
        self.chat_thread.start()

    def on_ai_response_received(self, response):
        """AI回复接收成功"""
        # 添加AI回复到聊天记录
        self.add_message_to_chat(response, is_user=False)

        # 恢复发送按钮
        self.send_btn.setEnabled(True)
        self.send_btn.setText("发送")

        # 播报提示
        self.announcer.speak("收到AI回复")

    def on_ai_response_error(self, error_msg):
        """AI回复出错"""
        # 显示错误信息
        error_response = f"❌ AI回复失败\n\n错误信息: {error_msg}\n\n请检查API配置或网络连接后重试。"
        self.add_message_to_chat(error_response, is_user=False)

        # 恢复发送按钮
        self.send_btn.setEnabled(True)
        self.send_btn.setText("发送")

        # 显示错误对话框
        QMessageBox.warning(self, "AI回复失败", f"获取AI回复时出错:\n{error_msg}")

    def clear_chat(self):
        """清空聊天记录"""
        reply = QMessageBox.question(self, "确认清空", "确定要清空所有聊天记录吗？",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

        if reply == QMessageBox.Yes:
            self.chat_display.clear()
            self.clear_chat_history()
            self.add_welcome_message()
            self.announcer.speak("聊天记录已清空")

    def save_to_chat_history(self, message, is_user=True):
        """保存消息到聊天历史"""
        try:
            self.chat_history.append({
                'content': message,
                'is_user': is_user,
                'timestamp': datetime.datetime.now().isoformat()
            })

            # 限制历史记录长度（最多保存50条）
            if len(self.chat_history) > 50:
                self.chat_history = self.chat_history[-50:]

        except Exception as e:
            print(f"保存聊天记录失败: {e}")

    def load_chat_history(self):
        """加载聊天历史"""
        try:
            # 这里可以添加从文件或数据库加载聊天历史的逻辑
            # 暂时使用空列表
            self.chat_history = []
        except Exception as e:
            print(f"加载聊天记录失败: {e}")

    def clear_chat_history(self):
        """清空聊天历史"""
        try:
            self.chat_history = []
        except Exception as e:
            print(f"清空聊天记录失败: {e}")