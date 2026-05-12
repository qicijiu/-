import cv2
import numpy as np
from ultralytics import YOLO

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
    def crop_egg_region(image, bbox):
        """根据边界框裁剪鸡蛋区域"""
        x1, y1, x2, y2 = bbox
        return image[y1:y2, x1:x2]

    @staticmethod
    def convert_to_opencv_format(pil_image):
        """将PIL图像转换为OpenCV格式"""
        if pil_image.mode == 'RGBA':
            # 处理带透明通道的图像
            image_array = np.array(pil_image)
            return cv2.cvtColor(image_array, cv2.COLOR_RGBA2BGRA)
        else:
            image_array = np.array(pil_image)
            return cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

