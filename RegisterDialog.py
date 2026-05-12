from PySide6.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve, QRect
from PySide6.QtGui import QCursor, QPixmap, QIcon
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QPushButton, QHBoxLayout, QLabel, QWidget,
    QLineEdit, QApplication, QMessageBox, QCheckBox, QFrame
)

from Config import Config


class RegisterDialog(QDialog):
    """现代化注册对话框"""

    def __init__(self, db_manager, parent=None):
        super().__init__(parent)
        self.db = db_manager
        self.drag_position = None

        # 初始化UI
        self.setup_ui()
        self.setup_animations()

    def setup_ui(self):
        """设置UI界面"""
        # 窗口基本设置 - 调整为更适合的尺寸
        self.setWindowTitle("🥚 用户注册")
        self.setFixedSize(450, 580)  # 减小宽度，略微调整高度
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)

        # 主布局 - 减少边距
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)  # 减小外边框
        main_layout.setSpacing(0)

        # 背景卡片
        self.background_card = QFrame()
        self.background_card.setObjectName("backgroundCard")
        self.background_card.setFrameShape(QFrame.NoFrame)

        # 卡片布局 - 优化内边距
        card_layout = QVBoxLayout(self.background_card)
        card_layout.setContentsMargins(25, 25, 25, 20)  # 减小卡片内边距
        card_layout.setSpacing(0)

        # 添加UI组件
        self.create_header(card_layout)
        card_layout.addSpacing(15)  # 减少头部与表单间距
        self.create_form(card_layout)
        card_layout.addSpacing(20)  # 减少表单与底部间距
        self.create_footer(card_layout)

        main_layout.addWidget(self.background_card)

        # 应用样式
        self.apply_styles()

    def create_header(self, layout):
        """创建头部区域"""
        # 顶部控制栏
        control_bar = QWidget()
        control_layout = QHBoxLayout(control_bar)
        control_layout.setContentsMargins(0, 0, 0, 0)
        control_layout.setSpacing(0)

        # 关闭按钮
        close_btn = QPushButton("×")
        close_btn.setObjectName("closeBtn")
        close_btn.setCursor(QCursor(Qt.PointingHandCursor))
        close_btn.setFixedSize(32, 32)
        close_btn.clicked.connect(self.reject)

        control_layout.addStretch()
        control_layout.addWidget(close_btn)

        # 主标题区域 - 减少间距
        header_widget = QWidget()
        header_layout = QVBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 5, 0, 10)  # 减少头部区域边距
        header_layout.setSpacing(10)  # 减少标题间间距
        header_layout.setAlignment(Qt.AlignCenter)

        # 应用图标 - 适当缩小
        self.icon_label = QLabel()
        self.icon_label.setPixmap(
            QPixmap(":/icons/app_icon.png").scaled(60, 60, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.icon_label.setAlignment(Qt.AlignCenter)

        # 标题文本
        title_label = QLabel("用户注册")
        title_label.setObjectName("titleLabel")
        title_label.setAlignment(Qt.AlignCenter)

        subtitle_label = QLabel("创建您的账户")
        subtitle_label.setObjectName("subtitleLabel")
        subtitle_label.setAlignment(Qt.AlignCenter)

        header_layout.addWidget(self.icon_label)
        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)

        layout.addWidget(control_bar)
        layout.addWidget(header_widget)

    def create_form(self, layout):
        """创建表单区域 - 优化间距确保输入框完全显示"""
        form_widget = QWidget()
        form_layout = QVBoxLayout(form_widget)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(12)  # 减少表单元素间距

        # 用户名输入
        username_group = QWidget()
        username_layout = QVBoxLayout(username_group)
        username_layout.setContentsMargins(0, 0, 0, 0)
        username_layout.setSpacing(4)  # 减少标签与输入框间距

        username_label = QLabel("用户名")
        username_label.setObjectName("inputLabel")

        self.username_input = QLineEdit()
        self.username_input.setObjectName("usernameInput")
        self.username_input.setPlaceholderText("请输入用户名")
        self.username_input.setMinimumHeight(42)  # 适当减小输入框高度
        self.username_input.textChanged.connect(self.on_input_changed)

        username_layout.addWidget(username_label)
        username_layout.addWidget(self.username_input)

        # 密码输入
        password_group = QWidget()
        password_layout = QVBoxLayout(password_group)
        password_layout.setContentsMargins(0, 0, 0, 0)
        password_layout.setSpacing(4)  # 减少标签与输入框间距

        password_label = QLabel("密码")
        password_label.setObjectName("inputLabel")

        self.password_input = QLineEdit()
        self.password_input.setObjectName("passwordInput")
        self.password_input.setPlaceholderText("请输入密码（至少6位）")
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setMinimumHeight(42)  # 适当减小输入框高度
        self.password_input.textChanged.connect(self.on_input_changed)

        password_layout.addWidget(password_label)
        password_layout.addWidget(self.password_input)

        # 确认密码
        confirm_group = QWidget()
        confirm_layout = QVBoxLayout(confirm_group)
        confirm_layout.setContentsMargins(0, 0, 0, 0)
        confirm_layout.setSpacing(4)  # 减少标签与输入框间距

        confirm_label = QLabel("确认密码")
        confirm_label.setObjectName("inputLabel")

        self.confirm_input = QLineEdit()
        self.confirm_input.setObjectName("confirmInput")
        self.confirm_input.setPlaceholderText("请再次输入密码")
        self.confirm_input.setEchoMode(QLineEdit.Password)
        self.confirm_input.setMinimumHeight(42)  # 适当减小输入框高度
        self.confirm_input.textChanged.connect(self.on_input_changed)
        self.confirm_input.returnPressed.connect(self.register)

        confirm_layout.addWidget(confirm_label)
        confirm_layout.addWidget(self.confirm_input)

        # 邮箱输入（可选）
        email_group = QWidget()
        email_layout = QVBoxLayout(email_group)
        email_layout.setContentsMargins(0, 0, 0, 0)
        email_layout.setSpacing(4)  # 减少标签与输入框间距

        email_label = QLabel("邮箱（可选）")
        email_label.setObjectName("inputLabel")

        self.email_input = QLineEdit()
        self.email_input.setObjectName("emailInput")
        self.email_input.setPlaceholderText("请输入邮箱地址")
        self.email_input.setMinimumHeight(42)  # 适当减小输入框高度
        self.email_input.returnPressed.connect(self.register)

        email_layout.addWidget(email_label)
        email_layout.addWidget(self.email_input)

        form_layout.addWidget(username_group)
        form_layout.addWidget(password_group)
        form_layout.addWidget(confirm_group)
        form_layout.addWidget(email_group)

        layout.addWidget(form_widget)

    def create_footer(self, layout):
        """创建底部区域 - 优化按钮大小和位置"""
        footer_widget = QWidget()
        footer_layout = QVBoxLayout(footer_widget)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(12)  # 减少底部元素间距

        # 注册按钮 - 调整大小
        self.register_btn = QPushButton("注 册")
        self.register_btn.setObjectName("registerBtn")
        self.register_btn.setCursor(QCursor(Qt.PointingHandCursor))
        self.register_btn.setMinimumHeight(48)  # 适当减小按钮高度
        self.register_btn.setFixedWidth(160)  # 适当减小按钮宽度
        self.register_btn.clicked.connect(self.register)
        self.register_btn.setEnabled(False)  # 初始禁用

        # 按钮容器
        btn_container = QWidget()
        btn_layout = QHBoxLayout(btn_container)
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.addStretch()
        btn_layout.addWidget(self.register_btn)
        btn_layout.addStretch()

        # 底部信息 - 减少间距
        info_widget = QWidget()
        info_layout = QVBoxLayout(info_widget)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(3)  # 减少信息行间距

        hint_label = QLabel("已有账户？")
        hint_label.setObjectName("hintLabel")
        hint_label.setAlignment(Qt.AlignCenter)

        login_link = QPushButton("立即登录")
        login_link.setObjectName("loginLink")
        login_link.setCursor(QCursor(Qt.PointingHandCursor))
        login_link.clicked.connect(self.accept)

        info_layout.addWidget(hint_label)
        info_layout.addWidget(login_link)

        footer_layout.addWidget(btn_container)
        footer_layout.addWidget(info_widget)

        layout.addWidget(footer_widget)

    def apply_styles(self):
        """应用现代化样式"""
        self.setStyleSheet(f"""
            /* 背景卡片 */
            #backgroundCard {{
                background-color: rgba(255, 255, 255, 0.98);
                border-radius: 18px;
                border: 1px solid rgba(0, 0, 0, 0.05);
                box-shadow: 0 12px 40px rgba(0, 0, 0, 0.12);
            }}

            /* 标题样式 */
            #titleLabel {{
                color: {Config.PRIMARY_COLOR};
                font-size: 22px;
                font-weight: 600;
                margin: 0;
            }}

            #subtitleLabel {{
                color: {Config.TEXT_SECONDARY};
                font-size: 14px;
                font-weight: 400;
                margin: 0;
            }}

            /* 输入框标签 */
            #inputLabel {{
                color: {Config.TEXT_PRIMARY};
                font-size: 13px;
                font-weight: 500;
            }}

            /* 输入框样式 - 确保内容完全显示 */
            QLineEdit {{
                background-color: rgba(248, 250, 252, 0.8);
                border: 1px solid #e2e8f0;
                border-radius: 8px;
                padding: 10px 14px;  /* 减少内边距 */
                font-size: 14px;
                color: {Config.TEXT_PRIMARY};
                width: 100%;  /* 确保输入框占满可用宽度 */
            }}

            QLineEdit:focus {{
                border-color: {Config.PRIMARY_COLOR};
                background-color: white;
            }}

            /* 注册按钮 */
            #registerBtn {{
                background-color: {Config.PRIMARY_COLOR};
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px;
                font-size: 15px;
                font-weight: 500;
            }}

            #registerBtn:hover {{
                background-color: {Config.PRIMARY_DARK};
            }}

            #registerBtn:pressed {{
                background-color: {Config.PRIMARY_DARK};
            }}

            #registerBtn:disabled {{
                background-color: #cbd5e0;
                color: #94a3b8;
            }}

            /* 登录链接 */
            #loginLink {{
                background-color: transparent;
                color: {Config.PRIMARY_COLOR};
                border: none;
                font-size: 13px;
                font-weight: 500;
                text-decoration: underline;
                padding: 5px;
            }}

            #loginLink:hover {{
                color: {Config.PRIMARY_DARK};
            }}

            /* 关闭按钮 */
            #closeBtn {{
                background-color: transparent;
                border: none;
                border-radius: 16px;
                padding: 6px;
                font-size: 18px;
                color: #94a3b8;
            }}

            #closeBtn:hover {{
                background-color: rgba(239, 68, 68, 0.1);
                color: #ef4444;
            }}

            /* 提示信息 */
            #hintLabel {{
                color: #94a3b8;
                font-size: 12px;
            }}
        """)

    def setup_animations(self):
        """设置动画效果"""
        # 窗口淡入动画
        self.fade_animation = QPropertyAnimation(self, b"windowOpacity")
        self.fade_animation.setDuration(300)
        self.fade_animation.setStartValue(0.0)
        self.fade_animation.setEndValue(1.0)
        self.fade_animation.setEasingCurve(QEasingCurve.OutQuad)

    def showEvent(self, event):
        """显示事件 - 启动动画"""
        self.fade_animation.start()
        super().showEvent(event)

    def mousePressEvent(self, event):
        """支持窗口拖动"""
        if event.button() == Qt.LeftButton:
            self.drag_position = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if event.buttons() == Qt.LeftButton and self.drag_position is not None:
            self.move(event.globalPosition().toPoint() - self.drag_position)
            event.accept()

    def on_input_changed(self):
        """输入框内容变化时检查表单"""
        username = self.username_input.text().strip()
        password = self.password_input.text().strip()
        confirm = self.confirm_input.text().strip()

        # 基本验证：用户名和密码不为空，密码长度至少6位，两次密码一致
        is_valid = (
                len(username) >= 1 and
                len(password) >= 6 and
                password == confirm
        )

        self.register_btn.setEnabled(is_valid)

    def register(self):
        """执行用户注册"""
        print("注册按钮被点击")  # 调试信息

        if not self.register_btn.isEnabled():
            print("注册按钮被禁用")  # 调试信息
            return

        username = self.username_input.text().strip()
        password = self.password_input.text().strip()
        email = self.email_input.text().strip()

        print(f"尝试注册 - 用户名: {username}, 密码长度: {len(password)}, 邮箱: {email}")  # 调试信息

        # 显示加载状态
        original_text = self.register_btn.text()
        self.register_btn.setText("注册中...")
        self.register_btn.setEnabled(False)
        QApplication.processEvents()

        try:
            # 调用数据库管理器注册用户
            success, message = self.db.register_user(username, password, email)
            print(f"注册结果 - 成功: {success}, 消息: {message}")  # 调试信息

            if success:
                # 注册成功
                self.register_btn.setText("注册成功 ✓")
                QTimer.singleShot(800, self.accept)

                # 显示成功消息
                QMessageBox.information(self, "注册成功",
                                        f"用户 {username} 注册成功！\n\n请使用新账户登录系统。")
            else:
                # 注册失败
                self.register_btn.setText(original_text)
                self.on_input_changed()  # 重新启用按钮状态检查
                self.show_error_message(message)

        except Exception as e:
            print(f"注册过程中出错: {e}")  # 调试信息
            self.register_btn.setText(original_text)
            self.on_input_changed()  # 重新启用按钮状态检查
            self.show_error_message(f"注册过程出错: {str(e)}")

    def show_error_message(self, message):
        """显示错误消息"""
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("注册失败")
        msg_box.setText(f"<b>{message}</b>")
        msg_box.setIcon(QMessageBox.Warning)
        msg_box.setStandardButtons(QMessageBox.Ok)

        # 自定义消息框样式
        msg_box.setStyleSheet(f"""
            QMessageBox {{
                background-color: white;
                border-radius: 12px;
            }}

            QMessageBox QLabel {{
                color: {Config.TEXT_PRIMARY};
                font-size: 14px;
            }}

            QMessageBox QPushButton {{
                background-color: {Config.PRIMARY_COLOR};
                color: white;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                min-width: 80px;
                font-size: 13px;
            }}

            QMessageBox QPushButton:hover {{
                background-color: {Config.PRIMARY_DARK};
            }}
        """)

        msg_box.exec()
