# 在 QwenRecognitionThread.py 中修改
from PySide6.QtCore import QThread, Signal


class QwenRecognitionThread(QThread):
    finished = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, image_path, qwen_model):
        super().__init__()
        self.image_path = image_path
        self.qwen_model = qwen_model
        self.egg_types = {
            'brown-egg': '正常棕色鸡蛋',
            'brown-egg-crack': '裂纹棕色鸡蛋',
            'brown-egg-dirty': '污渍棕色鸡蛋',
            'white-egg': '正常白色鸡蛋',
            'white-egg-crack': '裂纹白色鸡蛋',
            'white-egg-dirty': '污渍白色鸡蛋'
        }

    def run(self):
        try:
            import time
            start_time = time.time()

            # 调用API进行识别
            raw_result = self.qwen_model.recognize_image(self.image_path)

            # 确保 raw_result 是字符串
            if isinstance(raw_result, dict):
                raw_result_str = raw_result.get('raw_result', str(raw_result))
            else:
                raw_result_str = str(raw_result)

            # 解析识别结果
            egg_type = self._parse_egg_type(raw_result_str)
            is_normal = self._check_if_normal(egg_type)

            processing_time = int((time.time() - start_time) * 1000)

            result = {
                'type': egg_type,
                'is_normal': is_normal,
                'raw_result': raw_result_str,  # 确保是字符串
                'time_ms_raw': processing_time
            }

            self.finished.emit(result)

        except Exception as e:
            self.error_occurred.emit(str(e))

    def _parse_egg_type(self, raw_result):
        """从原始结果中解析鸡蛋类型"""
        # 确保输入是字符串
        if isinstance(raw_result, dict):
            raw_result_str = str(raw_result)
        else:
            raw_result_str = str(raw_result)

        result_lower = raw_result_str.lower()

        # 在结果中查找预定义的鸡蛋类型
        for egg_type in self.egg_types.keys():
            if egg_type in result_lower:
                return egg_type

        # 如果没找到精确匹配，尝试模糊匹配
        if 'brown' in result_lower:
            if 'crack' in result_lower:
                return 'brown-egg-crack'
            elif 'dirty' in result_lower or 'stain' in result_lower or 'spot' in result_lower:
                return 'brown-egg-dirty'
            else:
                return 'brown-egg'
        elif 'white' in result_lower:
            if 'crack' in result_lower:
                return 'white-egg-crack'
            elif 'dirty' in result_lower or 'stain' in result_lower or 'spot' in result_lower:
                return 'white-egg-dirty'
            else:
                return 'white-egg'

        # 默认返回最常见的类型
        return 'brown-egg'

    def _check_if_normal(self, egg_type):
        """检查是否为正常鸡蛋"""
        normal_types = ['brown-egg', 'white-egg']
        return egg_type in normal_types