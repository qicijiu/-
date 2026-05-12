import bcrypt
# --------------------------- 密码工具类 ---------------------------
class PasswordUtils:
    """密码加密验证工具类"""

    @staticmethod
    def hash_password(password):
        """使用bcrypt加密密码"""
        salt = bcrypt.gensalt()
        return bcrypt.hashpw(password.encode('utf-8'), salt)

    @staticmethod
    def verify_password(password, hashed_password):
        """验证密码"""
        if isinstance(hashed_password, str):
            hashed_password = hashed_password.encode('utf-8')
        return bcrypt.checkpw(password.encode('utf-8'), hashed_password)

