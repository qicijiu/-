import cv2
import numpy as np
import requests
from ultralytics import YOLO

class APIMattingService:
    """API抠图服务"""

    def __init__(self):
        self.api_url = "https://api.remove.bg/v1.0/removebg"
        self.api_key = ""
        self.is_configured = False

    def set_api_key(self, api_key):
        """设置API密钥"""
        self.api_key = api_key.strip()
        self.is_configured = bool(self.api_key)

    def remove_background_api(self, image_path):
        """使用API进行背景移除"""
        if not self.is_configured:
            raise ValueError("请先配置API密钥")

        try:
            # 读取图像文件
            with open(image_path, 'rb') as file:
                image_data = file.read()

            # 准备请求
            files = {'image_file': image_data}
            data = {
                'size': 'auto',
                'format': 'png'
            }
            headers = {
                'X-Api-Key': self.api_key
            }

            # 发送请求
            response = requests.post(
                self.api_url,
                files=files,
                data=data,
                headers=headers,
                timeout=30
            )

            if response.status_code == 200:
                # 将返回的图像数据转换为OpenCV格式
                image_array = np.frombuffer(response.content, np.uint8)
                result_image = cv2.imdecode(image_array, cv2.IMREAD_UNCHANGED)
                return result_image
            else:
                error_msg = f"API请求失败: {response.status_code} - {response.text}"
                raise Exception(error_msg)

        except requests.exceptions.Timeout:
            raise Exception("API请求超时，请检查网络连接")
        except requests.exceptions.RequestException as e:
            raise Exception(f"网络请求错误: {str(e)}")
        except Exception as e:
            raise Exception(f"抠图处理失败: {str(e)}")


class ImagePreprocessor:
    """图像预处理器"""

    @staticmethod
    def remove_background(image):
        """简单的背景移除（基于颜色阈值）"""
        # 转换为HSV颜色空间
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 定义白色和浅色背景的范围
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])

        # 创建掩码
        mask = cv2.inRange(hsv, lower_white, upper_white)

        # 反转掩码（保留非白色区域）
        mask = cv2.bitwise_not(mask)

        # 应用形态学操作去除噪声
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 应用掩码
        result = cv2.bitwise_and(image, image, mask=mask)

        return result, mask

    @staticmethod
    def adjust_brightness_contrast(image, brightness=0, contrast=0):
        """调整亮度和对比度"""
        if brightness != 0:
            if brightness > 0:
                shadow = brightness
                highlight = 255
            else:
                shadow = 0
                highlight = 255 + brightness
            alpha_b = (highlight - shadow) / 255
            gamma_b = shadow
            image = cv2.addWeighted(image, alpha_b, image, 0, gamma_b)

        if contrast != 0:
            f = 131 * (contrast + 127) / (127 * (131 - contrast))
            alpha_c = f
            gamma_c = 127 * (1 - f)
            image = cv2.addWeighted(image, alpha_c, image, 0, gamma_c)

        return image

    @staticmethod
    def apply_gaussian_blur(image, kernel_size=5):
        """应用高斯模糊"""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    @staticmethod
    def apply_median_blur(image, kernel_size=5):
        """应用中值滤波"""
        return cv2.medianBlur(image, kernel_size)

    @staticmethod
    def apply_sharpen(image):
        """图像锐化"""
        kernel = np.array([[-1, -1, -1],
                           [-1, 9, -1],
                           [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def enhance_contrast_clahe(image, clip_limit=2.0, grid_size=(8, 8)):
        """使用CLAHE增强对比度"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def adjust_saturation(image, saturation=1.0):
        """调整饱和度"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = hsv[:, :, 1] * saturation
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    @staticmethod
    def normalize_image(image):
        """图像归一化"""
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)

    @staticmethod
    def remove_noise_bilateral(image, d=9, sigma_color=75, sigma_space=75):
        """使用双边滤波去除噪声"""
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

    @staticmethod
    def save_temp_image(image, temp_path="temp_processed_image.jpg"):
        """保存临时处理后的图像"""
        cv2.imwrite(temp_path, image)
        return temp_path
