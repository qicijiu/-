from PySide6.QtTextToSpeech import QTextToSpeech
# --------------------------- 音频播报类 ---------------------------
# --------------------------- 音频播报类 ---------------------------
class AudioAnnouncer:
    """音频播报管理类"""

    def __init__(self):
        self.speech = QTextToSpeech()
        self.available_engines = QTextToSpeech.availableEngines()
        self.is_available = len(self.available_engines) > 0

        if self.is_available:
            print(f"可用语音引擎: {self.available_engines}")
            # 设置语音参数
            self.speech.setRate(0.0)  # 语速
            self.speech.setPitch(0.0)  # 音调
            self.speech.setVolume(1.0)  # 音量
        else:
            print("警告: 未找到可用的语音引擎")

    def speak(self, text):
        """播报文本"""
        if self.is_available:
            self.speech.say(text)
        else:
            print(f"模拟播报: {text}")

    def speak_detection_result(self, result_type, confidence=None, total_eggs=None, good_eggs=None, bad_eggs=None):
        """播报检测结果"""
        if result_type == "image_detection":
            if total_eggs is not None:
                if bad_eggs == 0:
                    text = "检测完成，所有鸡蛋正常"
                else:
                    text = "检测完成，发现异常鸡蛋"
                self.speak(text)

        elif result_type == "api_detection":
            text = "API识别完成"
            self.speak(text)

    def speak_status(self, status_type, message=""):
        """播报状态信息"""
        status_mapping = {
            "start": "开始检测",
            "complete": "检测完成",
            "error": "检测出错",
            "loading": "正在加载模型",
            "camera_start": "摄像头检测开始",
            "camera_stop": "摄像头检测停止"
        }

        base_text = status_mapping.get(status_type, "")
        if message:
            text = f"{base_text}，{message}"
        else:
            text = base_text

        if text:
            self.speak(text)