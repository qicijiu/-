import torch
from ultralytics import YOLO
# --------------------------- 设备信息类 ---------------------------
class DeviceInfo:
    """设备信息管理类"""

    @staticmethod
    def is_gpu_available():
        """检查是否有可用的GPU"""
        return torch.cuda.is_available()

    @staticmethod
    def get_device_name():
        """获取设备名称"""
        if DeviceInfo.is_gpu_available():
            return torch.cuda.get_device_name(0)
        return "CPU"

    @staticmethod
    def get_device():
        """获取设备标识符（用于YOLO）"""
        return 0 if DeviceInfo.is_gpu_available() else "cpu"

    @staticmethod
    def get_device_info_text():
        """获取设备信息文本"""
        if DeviceInfo.is_gpu_available():
            return f"运行设备: GPU ✅\n{DeviceInfo.get_device_name()}"
        return "运行设备: CPU ⚠️"

    @staticmethod
    def get_device_info_style():
        """获取设备信息显示样式"""
        return "color: green;" if DeviceInfo.is_gpu_available() else "color: orange;"

