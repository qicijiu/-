import sys
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QDialog
from Config import Config
from DatabaseManager import DatabaseManager
from LoginDialog import LoginDialog
from MainWindow import MainWindow

# --------------------------- 应用程序入口 ---------------------------
def main():
    """应用程序入口点"""
    app = QApplication(sys.argv)

    # 设置应用程序字体
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)

    # 显示登录对话框
    db_manager = DatabaseManager()
    login_dialog = LoginDialog(db_manager)

    if login_dialog.exec() == QDialog.Accepted:
        current_user = login_dialog.logged_in_user
        window = MainWindow(current_user, db_manager)  # 传递数据库管理器
        window.show()

        # 播报欢迎信息
        window.announcer.speak(f"欢迎{current_user['username']}，蛋无虚发——智能鸡蛋检测系统启动完成")

        sys.exit(app.exec())
    else:
        print("用户取消登录，程序退出")

if __name__ == "__main__":
    main()