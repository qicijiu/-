import requests
import base64
from ultralytics import YOLO

class APIDetectionService:
    """API检测服务"""

    def __init__(self):
        self.api_url = ""  # 检测API地址
        self.api_key = ""  # API密钥
        self.is_configured = False

    def configure_api(self, api_url, api_key):
        """配置API参数"""
        self.api_url = api_url.strip()
        self.api_key = api_key.strip()
        self.is_configured = bool(self.api_url and self.api_key)

    def detect_via_api(self, image_path):
        """通过API进行图像检测"""
        if not self.is_configured:
            raise ValueError("请先配置API检测服务")

        try:
            # 读取并编码图像
            with open(image_path, 'rb') as file:
                image_data = base64.b64encode(file.read()).decode('utf-8')

            # 准备请求数据
            payload = {
                'image': image_data,
                'model': 'egg_detection',
                'confidence_threshold': 0.5
            }

            headers = {
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {self.api_key}'
            }

            # 发送请求
            response = requests.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()
                return self._parse_api_result(result)
            else:
                error_msg = f"API检测失败: {response.status_code} - {response.text}"
                raise Exception(error_msg)

        except requests.exceptions.Timeout:
            raise Exception("API检测请求超时")
        except requests.exceptions.RequestException as e:
            raise Exception(f"网络请求错误: {str(e)}")
        except Exception as e:
            raise Exception(f"API检测失败: {str(e)}")

    def _parse_api_result(self, api_result):
        """解析API返回结果"""

        # 这里需要根据实际的API返回格式进行调整
        # 假设返回格式为: {'detections': [{'bbox': [x1,y1,x2,y2], 'class': 'class_name', 'confidence': 0.95}, ...]}
        class MockResult:
            def __init__(self, detections):
                self.boxes = self.MockBoxes(detections)

            class MockBoxes:
                def __init__(self, detections):
                    self.detections = detections

                def __iter__(self):
                    return iter(self.detections)

                def __len__(self):
                    return len(self.detections)

        detections = []
        for det in api_result.get('detections', []):
            detections.append({
                'xyxy': [det['bbox']],
                'conf': [det['confidence']],
                'cls': [self._class_name_to_id(det['class'])]
            })

        return MockResult(detections)

    def _class_name_to_id(self, class_name):
        """将类别名称转换为ID"""
        class_mapping = {
            ['brow-egg-dirty', 'brown-egg', 'brown-egg-crack', 'white-egg', 'white-egg-crack', 'white-egg-dirty']
            : [0, 1, 2, 3, 4, 5]
        }
        return class_mapping.get(class_name, 0)

