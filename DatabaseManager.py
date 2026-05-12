import sqlite3
import json
from PasswordUtils import PasswordUtils


class DatabaseManager:
    """
    负责 SQLite 数据库的连接、初始化和用户/历史记录操作。
    """

    def __init__(self, db_path="egg_detection.db"):
        self.db_path = db_path
        self.init_database()

    def init_database(self):
        """初始化数据库结构并创建默认管理员用户"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS users
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY
                           AUTOINCREMENT,
                           username
                           TEXT
                           UNIQUE
                           NOT
                           NULL,
                           password
                           TEXT
                           NOT
                           NULL,
                           email
                           TEXT,
                           role
                           TEXT
                           DEFAULT
                           'user',
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP
                       )
                       ''')

        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS detection_history
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY
                           AUTOINCREMENT,
                           user_id
                           INTEGER,
                           image_path
                           TEXT
                           NOT
                           NULL,
                           result_data
                           TEXT
                           NOT
                           NULL,
                           detection_type
                           TEXT
                           NOT
                           NULL,
                           total_eggs
                           INTEGER,
                           good_eggs
                           INTEGER,
                           bad_eggs
                           INTEGER,
                           processing_time
                           REAL,
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP,
                           FOREIGN
                           KEY
                       (
                           user_id
                       ) REFERENCES users
                       (
                           id
                       )
                           )
                       ''')

        # 检查是否已存在管理员用户
        cursor.execute('SELECT COUNT(*) FROM users WHERE username = ?', ('admin',))
        if cursor.fetchone()[0] == 0:
            # 插入默认管理员用户
            hashed_password = PasswordUtils.hash_password('admin123')
            cursor.execute('''
                           INSERT INTO users (username, password, role)
                           VALUES (?, ?, ?)
                           ''', ('admin', hashed_password.decode('utf-8'), 'admin'))

        conn.commit()
        conn.close()

    def validate_user(self, username, password):
        """验证用户登录信息"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
                       SELECT id, username, password, role
                       FROM users
                       WHERE username = ?
                       ''', (username,))

        user_data = cursor.fetchone()
        conn.close()

        if user_data:
            try:
                if PasswordUtils.verify_password(password, user_data[2]):
                    return {
                        'id': user_data[0],
                        'username': user_data[1],
                        'role': user_data[3]
                    }
            except Exception as e:
                print(f"密码验证错误: {e}")
                return None
        return None

    def get_user_by_username(self, username):
        """根据用户名获取用户信息"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
                       SELECT id, username, email, role, created_at
                       FROM users
                       WHERE username = ?
                       ''', (username,))

        user_data = cursor.fetchone()
        conn.close()

        if user_data:
            return {
                'id': user_data[0],
                'username': user_data[1],
                'email': user_data[2],
                'role': user_data[3],
                'created_at': user_data[4]
            }
        return None

    def register_user(self, username, password, email=""):
        """注册新用户"""
        print(f"开始注册用户: {username}")  # 调试信息

        # 检查用户名是否已存在
        if self.get_user_by_username(username):
            print("用户名已存在")  # 调试信息
            return False, "用户名已存在"

        # 创建新用户
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # 对密码进行哈希处理
            hashed_password = PasswordUtils.hash_password(password)

            cursor.execute('''
                           INSERT INTO users (username, password, email, role)
                           VALUES (?, ?, ?, ?)
                           ''', (username, hashed_password.decode('utf-8'), email, 'user'))

            conn.commit()
            conn.close()

            print(f"用户 {username} 注册成功")  # 调试信息
            return True, "注册成功"

        except sqlite3.IntegrityError as e:
            print(f"数据库完整性错误: {e}")  # 调试信息
            return False, "用户名已存在"
        except Exception as e:
            print(f"注册失败错误: {e}")  # 调试信息
            return False, f"注册失败: {str(e)}"

    def save_detection_result(self, user_id, image_path, result_data, detection_type):
        """保存检测结果到数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # 将结果数据转换为JSON字符串
            result_json = json.dumps(result_data, ensure_ascii=False)

            # 提取统计信息
            total_eggs = result_data.get('total', 0)
            good_eggs = result_data.get('good', 0)
            bad_eggs = result_data.get('bad', 0)
            processing_time = result_data.get('time_ms_raw', 0)

            # 如果是API检测类型，设置默认值
            if detection_type == "type":
                total_eggs = 1
                good_eggs = 1 if result_data.get('is_normal', False) else 0
                bad_eggs = 0 if result_data.get('is_normal', False) else 1
                processing_time = result_data.get('time_ms_raw', 0)

            cursor.execute('''
                           INSERT INTO detection_history
                           (user_id, image_path, result_data, detection_type, total_eggs, good_eggs, bad_eggs,
                            processing_time)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                           ''', (user_id, image_path, result_json, detection_type, total_eggs, good_eggs, bad_eggs,
                                 processing_time))

            conn.commit()
            print(f"检测结果已保存到数据库: {image_path}")

        except Exception as e:
            print(f"保存检测结果失败: {e}")
            conn.rollback()
            raise e
        finally:
            conn.close()

    def get_detection_history(self, user_id=None, limit=100):
        """获取检测历史记录"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            if user_id:
                cursor.execute('''
                               SELECT dh.*, u.username
                               FROM detection_history dh
                                        JOIN users u ON dh.user_id = u.id
                               WHERE dh.user_id = ?
                               ORDER BY dh.created_at DESC LIMIT ?
                               ''', (user_id, limit))
            else:
                cursor.execute('''
                               SELECT dh.*, u.username
                               FROM detection_history dh
                                        JOIN users u ON dh.user_id = u.id
                               ORDER BY dh.created_at DESC LIMIT ?
                               ''', (limit,))

            results = cursor.fetchall()
            return results

        except Exception as e:
            print(f"获取检测历史失败: {e}")
            return []
        finally:
            conn.close()

    def get_user_stats(self, user_id):
        """获取用户统计信息"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute('''
                           SELECT COUNT(*)             as total_detections,
                                  SUM(total_eggs)      as total_eggs,
                                  SUM(good_eggs)       as total_good_eggs,
                                  SUM(bad_eggs)        as total_bad_eggs,
                                  AVG(processing_time) as avg_processing_time
                           FROM detection_history
                           WHERE user_id = ?
                           ''', (user_id,))

            stats = cursor.fetchone()
            return {
                'total_detections': stats[0] or 0,
                'total_eggs': stats[1] or 0,
                'total_good_eggs': stats[2] or 0,
                'total_bad_eggs': stats[3] or 0,
                'avg_processing_time': stats[4] or 0
            }

        except Exception as e:
            print(f"获取用户统计失败: {e}")
            return {}
        finally:
            conn.close()