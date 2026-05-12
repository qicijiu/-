# --------------------------- 主窗口类 ---------------------------
from ultralytics import YOLO
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QTableWidget, QTableWidgetItem,
    QProgressBar, QDialog, QHeaderView, QLineEdit, QMessageBox, QComboBox,
    QSizePolicy, QScrollArea, QGridLayout, QCheckBox, QFrame, QTextEdit
)
from PySide6.QtGui import (
    QPixmap, QFont, QImage, QPainter, QColor, QCursor, QPen, QIcon
)
from APITab import APITab
from ChatTab import ChatTab  # 导入新的聊天标签页
from AudioAnnouncer import AudioAnnouncer
from Config import Config
from ImageTab import ImageTab
from Sidebar import Sidebar


class MainWindow(QMainWindow):
    """主窗口类"""

    def __init__(self, current_user, db_manager):
        super().__init__()
        self.current_user = current_user
        self.db = db_manager  # 接收数据库管理器
        self.announcer = AudioAnnouncer()
        self.resize(800, 600)
        self.center_window()
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle(f"蛋无虚发————智能鸡蛋检测系统 - {self.current_user['username']}")
        self.resize(Config.WINDOW_DEFAULT_WIDTH, Config.WINDOW_DEFAULT_HEIGHT)
        self.setMinimumSize(Config.WINDOW_MIN_WIDTH, Config.WINDOW_MIN_HEIGHT)

        # 主部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        # 主布局
        main_layout = QHBoxLayout(main_widget)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)

        # 侧边栏
        self.sidebar = Sidebar()
        self.sidebar.setMinimumWidth(250)
        self.sidebar.setMaximumWidth(300)
        main_layout.addWidget(self.sidebar)

        # 主内容区
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setSpacing(0)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # 标题栏
        self.create_header(content_layout)

        # 标签页
        self.create_tabs(content_layout)

        main_layout.addWidget(content_widget)

        # 应用样式
        self.apply_styles()

        # 居中显示
        self.center_window()

    def create_header(self, layout):
        """创建标题区域"""
        header_widget = QWidget()
        header_layout = QVBoxLayout(header_widget)
        header_layout.setContentsMargins(20, 20, 20, 20)

        title = QLabel("🥚 蛋无虚发————智能鸡蛋检测系统")
        title.setFont(QFont("Microsoft YaHei", 28, QFont.Bold))
        title.setStyleSheet(f"color: {Config.PRIMARY_COLOR}; margin-bottom: 5px;")

        user_info = QLabel(f"欢迎，{self.current_user['username']} ({self.current_user['role']})")
        user_info.setFont(QFont("Microsoft YaHei", 12))
        user_info.setStyleSheet(f"color: {Config.TEXT_SECONDARY};")

        header_layout.addWidget(title)
        header_layout.addWidget(user_info)
        layout.addWidget(header_widget)

    def create_tabs(self, layout):
        """创建标签页"""
        self.tabs = QTabWidget()
        self.tabs.setFont(QFont("Microsoft YaHei", 12))

        # 检测记录表
        self.record_table = QTableWidget(0, 5)
        self.record_table.setHorizontalHeaderLabels(Config.TABLE_HEADERS['record'])
        self.record_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        # 创建所有标签页
        self.create_all_tabs()

        layout.addWidget(self.tabs)

    def create_all_tabs(self):
        """创建所有标签页"""
        # 图像检测标签页
        self.image_tab = ImageTab(self.sidebar, self.record_table, self.announcer, self.current_user, self.db)
        self.tabs.addTab(self.image_tab, "📸 传统模型检测")

        # 智能检测标签页（合并API检测和智能对话）
        self.smart_tab = SmartDetectionTab(self.sidebar, self.record_table, self.announcer, self.current_user, self.db)
        self.tabs.addTab(self.smart_tab, "🤖 智能检测")

        # 检测记录标签页
        self.tabs.addTab(self.record_table, "📊 检测记录")

    def apply_styles(self):
        """应用样式"""
        self.setStyleSheet(f"""
            QMainWindow {{
                background: {Config.BACKGROUND_COLOR};
            }}
            QTabWidget::pane {{
                border: 1px solid {Config.PRIMARY_LIGHT};
                border-radius: 8px;
                background: white;
                margin-top: 5px;
            }}
            QTabBar::tab {{
                background: {Config.SURFACE_COLOR};
                border: 1px solid {Config.PRIMARY_LIGHT};
                border-bottom: none;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                min-width: 120px;
                min-height: 40px;
                padding: 10px 20px;
                margin-right: 2px;
                font-weight: bold;
                color: {Config.PRIMARY_DARK};
            }}
            QTabBar::tab:selected {{
                background: {Config.PRIMARY_COLOR};
                color: white;
                border-color: {Config.PRIMARY_COLOR};
            }}
            QTabBar::tab:hover {{
                background: {Config.PRIMARY_LIGHT};
                color: white;
            }}
        """)

    def center_window(self):
        """居中显示窗口"""
        screen = QApplication.primaryScreen()
        screen_geometry = screen.geometry()
        x = (screen_geometry.width() - self.width()) // 2
        y = (screen_geometry.height() - self.height()) // 2
        self.move(x, y)


class SmartDetectionTab(QWidget):
    """智能检测标签页 - 合并API检测和智能对话功能"""

    def __init__(self, sidebar, record_table, announcer, current_user, db_manager):
        super().__init__()
        self.sidebar = sidebar
        self.record_table = record_table
        self.announcer = announcer
        self.current_user = current_user
        self.db = db_manager
        self.init_ui()

    def init_ui(self):
        """初始化智能检测标签页UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(20)
        layout.setContentsMargins(20, 20, 20, 20)

        # 创建子标签页
        self.sub_tabs = QTabWidget()
        self.sub_tabs.setFont(QFont("Microsoft YaHei", 10))

        # API检测子标签页
        self.api_subtab = APITab(self.sidebar, self.record_table, self.announcer, self.current_user, self.db)
        self.sub_tabs.addTab(self.api_subtab, "🌐 API检测")

        # 智能对话子标签页
        self.chat_subtab = ChatTab(self.sidebar, self.announcer, self.current_user)
        self.sub_tabs.addTab(self.chat_subtab, "💬 智能对话")

        layout.addWidget(self.sub_tabs)

        # 应用样式
        self.apply_subtab_styles()

    def apply_subtab_styles(self):
        """应用子标签页样式"""
        self.sub_tabs.setStyleSheet(f"""
            QTabWidget::pane {{
                border: 1px solid {Config.PRIMARY_LIGHT};
                border-radius: 8px;
                background: white;
                margin-top: 5px;
            }}
            QTabBar::tab {{
                background: {Config.SURFACE_COLOR};
                border: 1px solid {Config.PRIMARY_LIGHT};
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                min-width: 100px;
                min-height: 35px;
                padding: 8px 16px;
                margin-right: 2px;
                font-weight: bold;
                color: {Config.PRIMARY_DARK};
            }}
            QTabBar::tab:selected {{
                background: {Config.ACCENT_COLOR};
                color: white;
                border-color: {Config.ACCENT_COLOR};
            }}
            QTabBar::tab:hover {{
                background: {Config.PRIMARY_LIGHT};
                color: white;
            }}
        """)