# 加载最佳模型进行推理
from ultralytics import YOLO
model = YOLO("D:\\Users\\30266\\Desktop\\蛋无虚发1\\蛋无虚发\\runs\\detect\\egg_detection_enhanced_v2\\weights\\best.pt")

# 进行检测
results = model.predict("D:\\Users\\30266\\Desktop\\数据集大全\\seg\\test\\images", conf=0.5)
