import sys
import os
import traceback
# 添加当前目录到 Python 路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from RegisterDialog import RegisterDialog
from PySide6.QtCore import Qt, QSettings, QTimer, QPropertyAnimation, QEasingCurve, QRect, QSize
from PySide6.QtGui import QCursor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QPushButton, QHBoxLayout, QLabel, QWidget,
    QLineEdit, QApplication, QMessageBox, QCheckBox, QSizePolicy, QFrame
)

from Config import Config


class LoginDialog(QDialog):
    """现代化美观大气的登录对话框"""

    def __init__(self, db_manager, parent=None):
        super().__init__(parent)
        self.db = db_manager
        self.logged_in_user = None
        self.drag_position = None

        # 初始化UI
        self.setup_ui()
        self.setup_animations()
        self.load_saved_credentials()

        # 设置初始焦点
        self.username_input.setFocus()

    def setup_ui(self):
        """设置UI界面"""
        # 窗口基本设置 - 增大窗口尺寸
        self.setWindowTitle("蛋无虚发————🥚 智能鸡蛋检测系统")
        self.setFixedSize(650, 750)  # 增大窗口尺寸
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)

        # 主布局
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(30, 30, 30, 30)
        main_layout.setSpacing(0)

        # 背景卡片
        self.background_card = QFrame()
        self.background_card.setObjectName("backgroundCard")
        self.background_card.setFrameShape(QFrame.NoFrame)

        # 卡片布局 - 减少内边距
        card_layout = QVBoxLayout(self.background_card)
        card_layout.setContentsMargins(30, 30, 30, 25)  # 减少内边距
        card_layout.setSpacing(0)

        # 添加UI组件
        self.create_header(card_layout)
        card_layout.addSpacing(15)  # 减少间距
        self.create_form(card_layout)
        card_layout.addSpacing(20)  # 减少间距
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
        close_btn = QPushButton()
        close_btn.setObjectName("closeBtn")
        close_btn.setCursor(QCursor(Qt.PointingHandCursor))
        close_btn.setFixedSize(32, 32)
        close_btn.setIcon(QIcon.fromTheme("window-close"))
        close_btn.clicked.connect(self.reject)

        control_layout.addStretch()
        control_layout.addWidget(close_btn)

        # 主标题区域
        header_widget = QWidget()
        header_layout = QVBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 5, 0, 15)  # 减少内边距
        header_layout.setSpacing(8)  # 减少间距
        header_layout.setAlignment(Qt.AlignCenter)

        # 应用图标 - 缩小图标
        self.icon_label = QLabel()
        # 如果图标文件不存在，使用文本替代
        icon_path = ":/icons/app_icon.png"
        if os.path.exists(icon_path.replace(":", "")):
            self.icon_label.setPixmap(
                QPixmap(icon_path).scaled(70, 70, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.icon_label.setText("🥚")
            self.icon_label.setStyleSheet("font-size: 50px;")
        self.icon_label.setAlignment(Qt.AlignCenter)

        # 主标题 - 蛋无虚发（大字体）
        main_title_label = QLabel("蛋无虚发")
        main_title_label.setObjectName("mainTitleLabel")
        main_title_label.setAlignment(Qt.AlignCenter)

        # 副标题 - 智能鸡蛋检测系统（小字体）
        sub_title_label = QLabel("智能鸡蛋检测系统")
        sub_title_label.setObjectName("subTitleLabel")
        sub_title_label.setAlignment(Qt.AlignCenter)

        # 标语
        slogan_label = QLabel("安全 · 精准 · 高效")
        slogan_label.setObjectName("sloganLabel")
        slogan_label.setAlignment(Qt.AlignCenter)

        header_layout.addWidget(self.icon_label)
        header_layout.addWidget(main_title_label)
        header_layout.addWidget(sub_title_label)
        header_layout.addWidget(slogan_label)

        layout.addWidget(control_bar)
        layout.addWidget(header_widget)

    def create_form(self, layout):
        """创建表单区域"""
        form_widget = QWidget()
        form_layout = QVBoxLayout(form_widget)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(15)  # 减少间距

        # 用户名输入
        username_group = QWidget()
        username_layout = QVBoxLayout(username_group)
        username_layout.setContentsMargins(0, 0, 0, 0)
        username_layout.setSpacing(6)  # 减少间距

        username_label = QLabel("用户名")
        username_label.setObjectName("inputLabel")

        self.username_input = QLineEdit()
        self.username_input.setObjectName("usernameInput")
        self.username_input.setPlaceholderText("请输入用户名")
        self.username_input.setMinimumHeight(45)  # 稍微减小高度
        self.username_input.returnPressed.connect(self.on_enter_pressed)

        username_layout.addWidget(username_label)
        username_layout.addWidget(self.username_input)

        # 密码输入
        password_group = QWidget()
        password_layout = QVBoxLayout(password_group)
        password_layout.setContentsMargins(0, 0, 0, 0)
        password_layout.setSpacing(6)  # 减少间距

        password_label = QLabel("密码")
        password_label.setObjectName("inputLabel")

        self.password_input = QLineEdit()
        self.password_input.setObjectName("passwordInput")
        self.password_input.setPlaceholderText("请输入密码")
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setMinimumHeight(45)  # 稍微减小高度
        self.password_input.returnPressed.connect(self.login)

        password_layout.addWidget(password_label)
        password_layout.addWidget(self.password_input)

        # 记住密码选项
        self.remember_check = QCheckBox("记住登录状态")
        self.remember_check.setObjectName("rememberCheck")

        form_layout.addWidget(username_group)
        form_layout.addWidget(password_group)
        form_layout.addWidget(self.remember_check)

        layout.addWidget(form_widget)

    def create_footer(self, layout):
        """创建底部区域"""
        footer_widget = QWidget()
        footer_layout = QVBoxLayout(footer_widget)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(12)  # 减少间距

        # 登录按钮
        self.login_btn = QPushButton("登 录")
        self.login_btn.setObjectName("loginBtn")
        self.login_btn.setCursor(QCursor(Qt.PointingHandCursor))
        self.login_btn.setMinimumHeight(45)  # 减小高度
        self.login_btn.setFixedWidth(180)  # 减小宽度
        self.login_btn.clicked.connect(self.login)

        # 注册按钮
        self.register_btn = QPushButton("注 册")
        self.register_btn.setObjectName("registerBtn")
        self.register_btn.setCursor(QCursor(Qt.PointingHandCursor))
        self.register_btn.setMinimumHeight(40)  # 减小高度
        self.register_btn.setFixedWidth(180)  # 减小宽度
        self.register_btn.clicked.connect(self.show_register_dialog)

        # 按钮容器 - 使用水平布局使按钮居中
        btn_container = QWidget()
        btn_layout = QHBoxLayout(btn_container)
        btn_layout.setContentsMargins(0, 0, 0, 0)
        btn_layout.setSpacing(12)  # 减少间距
        btn_layout.addStretch()
        btn_layout.addWidget(self.login_btn)
        btn_layout.addWidget(self.register_btn)
        btn_layout.addStretch()

        # 底部信息
        info_widget = QWidget()
        info_layout = QVBoxLayout(info_widget)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(4)  # 减少间距

        hint_label = QLabel("默认账号: admin / admin123")
        hint_label.setObjectName("hintLabel")
        hint_label.setAlignment(Qt.AlignCenter)

        version_label = QLabel("v2.1.0 · © 2025 蛋无虚发————智能鸡蛋检测系统")
        version_label.setObjectName("versionLabel")
        version_label.setAlignment(Qt.AlignCenter)
        version_label.setWordWrap(True)  # 允许文本换行

        info_layout.addWidget(hint_label)
        info_layout.addWidget(version_label)

        footer_layout.addWidget(btn_container)
        footer_layout.addWidget(info_widget)

        layout.addWidget(footer_widget)

    def apply_styles(self):
        """应用现代化样式"""
        self.setStyleSheet(f"""
            /* 背景卡片 */
            #backgroundCard {{
                background-color: rgba(255, 255, 255, 0.98);
                border-radius: 20px;
                border: 1px solid rgba(0, 0, 0, 0.05);
                box-shadow: 0 12px 40px rgba(0, 0, 0, 0.12);
            }}

            /* 主标题样式 - 蛋无虚发 */
            #mainTitleLabel {{
                color: {Config.PRIMARY_COLOR};
                font-size: 32px;  /* 增大字体大小 */
                font-weight: 700;  /* 加粗 */
                margin: 0;
                padding: 0;
                letter-spacing: 2px;  /* 字间距 */
            }}

            /* 副标题样式 - 智能鸡蛋检测系统 */
            #subTitleLabel {{
                color: {Config.TEXT_PRIMARY};
                font-size: 18px;  /* 中等大小 */
                font-weight: 500;
                margin: 0;
                padding: 0;
            }}

            /* 标语样式 */
            #sloganLabel {{
                color: {Config.TEXT_SECONDARY};
                font-size: 14px;
                font-weight: 400;
                margin: 0;
            }}

            /* 输入框标签 */
            #inputLabel {{
                color: {Config.TEXT_PRIMARY};
                font-size: 13px;  /* 减小字体大小 */
                font-weight: 500;
            }}

            /* 输入框样式 */
            QLineEdit {{
                background-color: rgba(248, 250, 252, 0.8);
                border: 1px solid #e2e8f0;
                border-radius: 10px;
                padding: 10px 14px;  /* 减小内边距 */
                font-size: 14px;
                color: {Config.TEXT_PRIMARY};
            }}

            QLineEdit:focus {{
                border-color: {Config.PRIMARY_COLOR};
                background-color: white;
            }}

            /* 记住密码复选框 */
            #rememberCheck {{
                color: {Config.TEXT_SECONDARY};
                font-size: 12px;  /* 减小字体大小 */
                spacing: 6px;  /* 减小间距 */
            }}

            #rememberCheck::indicator {{
                width: 16px;  /* 减小尺寸 */
                height: 16px;
                border: 1px solid #cbd5e0;
                border-radius: 4px;
            }}

            #rememberCheck::indicator:checked {{
                background-color: {Config.PRIMARY_COLOR};
                border-color: {Config.PRIMARY_COLOR};
            }}

            /* 登录按钮 */
            #loginBtn {{
                background-color: {Config.PRIMARY_COLOR};
                color: white;
                border: none;
                border-radius: 10px;
                padding: 12px;  /* 减小内边距 */
                font-size: 15px;  /* 减小字体大小 */
                font-weight: 500;
            }}

            #loginBtn:hover {{
                background-color: {Config.PRIMARY_DARK};
            }}

            #loginBtn:pressed {{
                background-color: {Config.PRIMARY_DARK};
            }}

            /* 注册按钮 */
            #registerBtn {{
                background-color: transparent;
                color: {Config.PRIMARY_COLOR};
                border: 1px solid {Config.PRIMARY_COLOR};
                border-radius: 10px;
                padding: 10px;  /* 减小内边距 */
                font-size: 14px;  /* 减小字体大小 */
                font-weight: 500;
            }}

            #registerBtn:hover {{
                background-color: rgba(37, 99, 235, 0.1);
            }}

            #registerBtn:pressed {{
                background-color: rgba(37, 99, 235, 0.2);
            }}

            /* 关闭按钮 */
            #closeBtn {{
                background-color: transparent;
                border: none;
                border-radius: 16px;
                padding: 6px;
            }}

            #closeBtn:hover {{
                background-color: rgba(239, 68, 68, 0.1);
            }}

            /* 提示信息 */
            #hintLabel {{
                color: #94a3b8;
                font-size: 11px;  /* 减小字体大小 */
            }}

            #versionLabel {{
                color: #cbd5e1;
                font-size: 10px;  /* 减小字体大小 */
            }}
        """)

    def setup_animations(self):
        """设置动画效果"""
        # 窗口淡入动画
        self.fade_animation = QPropertyAnimation(self, b"windowOpacity")
        self.fade_animation.setDuration(350)
        self.fade_animation.setStartValue(0.0)
        self.fade_animation.setEndValue(1.0)
        self.fade_animation.setEasingCurve(QEasingCurve.OutQuad)

        # 图标浮动动画
        self.icon_animation = QPropertyAnimation(self.icon_label, b"geometry")
        self.icon_animation.setDuration(2000)
        self.icon_animation.setLoopCount(-1)
        self.icon_animation.setStartValue(QRect(0, 0, 70, 70))
        self.icon_animation.setEndValue(QRect(0, -3, 70, 70))
        self.icon_animation.setEasingCurve(QEasingCurve.InOutSine)

    def showEvent(self, event):
        """显示事件 - 启动动画"""
        self.fade_animation.start()
        self.icon_animation.start()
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

    def on_enter_pressed(self):
        """回车键处理"""
        self.password_input.setFocus()

    def load_saved_credentials(self):
        """加载保存的凭据"""
        try:
            settings = QSettings("EggDetection", "Credentials")
            if settings.contains("username") and settings.contains("password"):
                username = settings.value("username")
                password = settings.value("password")
                self.username_input.setText(username)
                self.password_input.setText(password)
                self.remember_check.setChecked(True)
        except Exception as e:
            print(f"加载保存的凭据失败: {e}")

    def save_credentials(self):
        """保存凭据"""
        settings = QSettings("EggDetection", "Credentials")
        if self.remember_check.isChecked():
            settings.setValue("username", self.username_input.text())
            settings.setValue("password", self.password_input.text())
        else:
            settings.remove("username")
            settings.remove("password")

    def login(self):
        """登录验证"""
        username = self.username_input.text().strip()
        password = self.password_input.text().strip()

        if not username or not password:
            self.show_error_message("请输入用户名和密码")
            return

        # 显示加载状态
        original_text = self.login_btn.text()
        self.login_btn.setText("登录中...")
        self.login_btn.setEnabled(False)
        self.register_btn.setEnabled(False)
        QApplication.processEvents()

        # 验证用户
        user = self.db.validate_user(username, password)
        if user:
            self.logged_in_user = user
            self.save_credentials()

            # 登录成功动画
            self.login_btn.setText("登录成功 ✓")
            QTimer.singleShot(600, self.accept)
        else:
            self.login_btn.setText(original_text)
            self.login_btn.setEnabled(True)
            self.register_btn.setEnabled(True)
            self.show_error_message("用户名或密码错误")

    def show_register_dialog(self):
        """显示注册对话框"""
        print("注册按钮被点击")  # 调试信息

        # 禁用按钮防止重复点击
        self.register_btn.setEnabled(False)
        self.login_btn.setEnabled(False)

        try:
            # 检查RegisterDialog是否能够正常导入
            try:
                from RegisterDialog import RegisterDialog
                print("RegisterDialog导入成功")
            except ImportError as e:
                print(f"导入RegisterDialog失败: {e}")
                self.show_error_message(f"无法加载注册模块: {str(e)}")
                return

            # 检查数据库管理器
            if not self.db:
                print("数据库管理器为空")
                self.show_error_message("数据库连接异常")
                return

            print("创建注册对话框实例...")
            register_dialog = RegisterDialog(self.db, self)
            print("注册对话框创建成功")

            # 设置窗口属性 - 修复显示问题
            register_dialog.setWindowTitle("用户注册")
            register_dialog.setWindowModality(Qt.ApplicationModal)

            # 移除可能影响显示的窗口标志
            register_dialog.setWindowFlags(Qt.Dialog | Qt.WindowCloseButtonHint)

            # 设置对话框大小和位置
            register_dialog.setFixedSize(500, 600)

            # 计算居中位置
            screen_geometry = QApplication.primaryScreen().availableGeometry()
            x = (screen_geometry.width() - register_dialog.width()) // 2
            y = (screen_geometry.height() - register_dialog.height()) // 2
            register_dialog.move(x, y)

            # 确保对话框可见
            register_dialog.setAttribute(Qt.WA_ShowWithoutActivating, False)
            register_dialog.activateWindow()
            register_dialog.raise_()

            print("显示注册对话框...")

            # 使用show()而不是exec()来测试对话框是否能显示
            register_dialog.show()

            # 强制刷新和激活
            register_dialog.repaint()
            QApplication.processEvents()

            print(f"对话框是否可见: {register_dialog.isVisible()}")
            print(f"对话框几何位置: {register_dialog.geometry()}")

            # 如果show()能显示，再尝试使用exec()
            if register_dialog.isVisible():
                print("对话框显示成功，开始模态循环...")
                result = register_dialog.exec()
                print(f"注册对话框执行完成，结果: {result}")

                if result == QDialog.Accepted:
                    print("注册成功")
                    self.show_success_message("注册成功！请使用新账号登录。")
                else:
                    print("注册取消或失败")
            else:
                print("对话框未能显示，尝试备用方法...")
                # 备用方法：使用非模态方式
                register_dialog.setWindowModality(Qt.NonModal)
                register_dialog.show()
                register_dialog.activateWindow()
                register_dialog.raise_()

        except Exception as e:
            print(f"显示注册对话框时出错: {e}")
            print(traceback.format_exc())  # 打印完整堆栈跟踪
            self.show_error_message(f"无法打开注册窗口: {str(e)}")
        finally:
            # 重新启用按钮
            self.register_btn.setEnabled(True)
            self.login_btn.setEnabled(True)
            print("按钮已重新启用")
    def show_error_message(self, message):
        """显示错误消息"""
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("错误")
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

    def show_success_message(self, message):
        """显示成功消息"""
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("成功")
        msg_box.setText(f"<b>{message}</b>")
        msg_box.setIcon(QMessageBox.Information)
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