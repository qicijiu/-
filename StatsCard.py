# --------------------------- 统计信息卡片 ---------------------------
from PySide6.QtGui import QFont, Qt
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QVBoxLayout


class StatsCard(QWidget):
    """统计信息卡片组件"""

    def __init__(self, title, value, color, icon_text="", parent=None):
        super().__init__(parent)
        self.title = title
        self.value = value
        self.color = color
        self.icon_text = icon_text
        self.title_label = None
        self.value_label = None
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(8)

        # 图标和标题
        header_layout = QHBoxLayout()

        if self.icon_text:
            icon_label = QLabel(self.icon_text)
            icon_label.setFont(QFont("Microsoft YaHei", 14))
            icon_label.setStyleSheet(f"color: {self.color};")
            header_layout.addWidget(icon_label)

        self.title_label = QLabel(self.title)
        self.title_label.setFont(QFont("Microsoft YaHei", 10))
        self.title_label.setStyleSheet("color: #666;")
        header_layout.addWidget(self.title_label)
        header_layout.addStretch()

        layout.addLayout(header_layout)

        # 数值
        self.value_label = QLabel(str(self.value))
        self.value_label.setFont(QFont("Microsoft YaHei", 18, QFont.Bold))
        self.value_label.setStyleSheet(f"color: {self.color};")
        self.value_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.value_label)

        self.setLayout(layout)
        self.setStyleSheet(f"""
            StatsCard {{
                background: white;
                border: 1px solid #e0e0e0;
                border-radius: 8px;
                border-left: 4px solid {self.color};
            }}
        """)

    def update_value(self, new_value):
        """更新显示的值"""
        self.value_label.setText(str(new_value))

    def update_title(self, new_title):
        """更新标题"""
        self.title_label.setText(new_title)

    def update_color(self, new_color):
        """更新颜色"""
        self.value_label.setStyleSheet(f"color: {new_color};")
        self.setStyleSheet(f"""
            StatsCard {{
                background: white;
                border: 1px solid #e0e0e0;
                border-radius: 8px;
                border-left: 4px solid {new_color};
            }}
        """)