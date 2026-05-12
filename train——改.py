import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.nn.modules import Conv, C2f, Detect, Bottleneck
import math

device = "cuda" if torch.cuda.is_available() else "cpu"


# 简化的高效通道注意力 (ECA)
class SimplifiedECA(nn.Module):
    def __init__(self, channels, k_size=3):
        super(SimplifiedECA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y


# 空间注意力模块
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


# 改进的卷积模块 (集成ECA)
class EnhancedConv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super(EnhancedConv, self).__init__()
        self.conv = Conv(c1, c2, k, s, p, g, d, act)
        self.eca = SimplifiedECA(c2)

    def forward(self, x):
        return self.eca(self.conv(x))


# 改进的Bottleneck模块
class EnhancedBottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super(EnhancedBottleneck, self).__init__()
        c_ = int(c2 * e)
        self.cv1 = EnhancedConv(c1, c_, k[0], 1)
        self.cv2 = EnhancedConv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        if self.add:
            out = out + x
        # 应用空间注意力
        spatial_weights = self.spatial_att(out)
        return out * spatial_weights


# 改进的C2f模块
class EnhancedC2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super(EnhancedC2f, self).__init__()
        self.c = int(c2 * e)
        self.cv1 = EnhancedConv(c1, 2 * self.c, 1, 1)
        self.cv2 = EnhancedConv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            EnhancedBottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# 多尺度特征增强模块
class MultiScaleFeatureEnhance(nn.Module):
    def __init__(self, channels):
        super(MultiScaleFeatureEnhance, self).__init__()
        self.channels = channels

        # 多尺度卷积
        self.conv3x3 = nn.Conv2d(channels, channels // 4, 3, padding=1)
        self.conv5x5 = nn.Conv2d(channels, channels // 4, 5, padding=2)
        self.conv7x7 = nn.Conv2d(channels, channels // 4, 7, padding=3)
        self.conv1x1 = nn.Conv2d(channels, channels // 4, 1)

        self.eca = SimplifiedECA(channels)
        self.spatial_att = SpatialAttention()

        self.fusion_conv = nn.Conv2d(channels, channels, 1)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU()

    def forward(self, x):
        # 多尺度特征提取
        scale1 = self.conv1x1(x)
        scale2 = self.conv3x3(x)
        scale3 = self.conv5x5(x)
        scale4 = self.conv7x7(x)

        # 特征融合
        fused = torch.cat([scale1, scale2, scale3, scale4], dim=1)

        # 通道注意力
        fused = self.eca(fused)

        # 空间注意力
        spatial_weights = self.spatial_att(fused)
        fused = fused * spatial_weights

        # 最终融合
        out = self.fusion_conv(fused)
        out = self.bn(out)
        out = self.act(out)

        return out + x  # 残差连接


def enhance_yolo_model(model):
    """增强YOLO模型 - 更安全的方法"""
    print("开始增强YOLO模型结构...")

    # 获取模型的所有模块
    model_dict = dict(model.model.named_modules())

    # 只替换特定的C2f模块，避免结构不兼容
    for name, module in model.model.named_children():
        if isinstance(module, C2f):
            try:
                # 获取原始模块参数
                c1 = module.cv1.conv.in_channels
                c2 = module.cv2.conv.out_channels
                n = len(module.m)
                shortcut = getattr(module.m[0], 'add', False) if len(module.m) > 0 else False

                # 创建增强模块
                enhanced_module = EnhancedC2f(c1, c2, n, shortcut)

                # 替换模块
                setattr(model.model, name, enhanced_module)
                print(f"成功替换模块: {name}")

            except Exception as e:
                print(f"替换模块 {name} 时出错: {e}, 保持原结构")
                continue

    # 在检测头前添加多尺度特征增强
    try:
        # 找到检测头
        for name, module in model.model.named_children():
            if isinstance(module, Detect):
                # 获取检测头的输入通道数
                detect_channels = [m.conv.in_channels for m in module.m]

                # 为每个检测层添加多尺度增强
                multi_scale_modules = nn.ModuleList()
                for channels in detect_channels:
                    multi_scale_modules.append(MultiScaleFeatureEnhance(channels))

                # 将多尺度模块添加到模型中
                model.model.multi_scale_enhance = multi_scale_modules
                print("成功添加多尺度特征增强模块")
                break
    except Exception as e:
        print(f"添加多尺度特征增强时出错: {e}")

    print("模型增强完成!")
    return model


def validate_dataset_structure(data_path):
    """验证数据集结构"""
    import yaml

    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)

        print("=== 数据集配置验证 ===")
        print(f"类别数量 (nc): {data_config.get('nc', '未找到')}")
        print(f"类别名称: {data_config.get('names', '未找到')}")

        base_path = data_config.get('path', '')
        if base_path:
            train_path = os.path.join(base_path, data_config.get('train', ''))
            val_path = os.path.join(base_path, data_config.get('val', ''))

            print(f"数据集根路径: {base_path}")
            print(f"训练集路径: {train_path} - {'存在' if os.path.exists(train_path) else '不存在'}")
            print(f"验证集路径: {val_path} - {'存在' if os.path.exists(val_path) else '不存在'}")

            # 检查图像和标签文件
            if os.path.exists(train_path):
                images = [f for f in os.listdir(train_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                print(f"训练集图像数量: {len(images)}")

        return True
    except Exception as e:
        print(f"数据集验证失败: {e}")
        return False


if __name__ == '__main__':
    # 训练参数
    workers = 4  # 减少workers避免内存问题
    batch = 8  # 减小batch size
    data_name = "egg_detection_v2"
    data_path = 'data.yaml'

    # 确保路径是绝对路径
    data_path = os.path.abspath(data_path)
    print(f"数据路径: {data_path}")

    # 验证数据集
    if not validate_dataset_structure(data_path):
        print("数据集验证失败，请检查配置!")
        exit(1)

    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在!")
        exit(1)

    # 加载模型 - 使用较小的模型
    print("加载YOLO模型...")
    try:
        model = YOLO('yolo11n.pt')  # 使用nano版本减少内存使用
    except:
        model = YOLO('yolov8n.pt')  # 备用

    # 增强模型结构
    model = enhance_yolo_model(model)

    # 将模型移动到设备
    model.to(device)
    print(f"使用设备: {device}")

    train_name_path = 'runs/detect/egg_detection_v2'
    print(f"训练输出路径: {train_name_path}")

    # 检查检查点
    last_checkpoint = f"{train_name_path}/weights/last.pt"
    best_checkpoint = f"{train_name_path}/weights/best.pt"

    resume_training = False
    if os.path.exists(last_checkpoint):
        print(f"找到检查点: {last_checkpoint}")
        resume_training = True
    elif os.path.exists(best_checkpoint):
        print(f"找到最佳检查点: {best_checkpoint}")
        resume_training = True

    # 训练配置 - 针对鸡蛋检测优化
    imgsz = 640

    print("开始训练鸡蛋检测模型...")
    try:
        results = model.train(
            data=data_path,
            device=device,
            workers=workers,
            imgsz=imgsz,
            epochs=100,
            patience=25,
            batch=batch,
            optimizer='Adam',  # 使用Adam更稳定
            lr0=0.001,
            lrf=0.01,
            cos_lr=True,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            multi_scale=False,  # 先关闭多尺度训练
            rect=False,
            amp=False,  # 关闭AMP避免兼容性问题
            fraction=1.0,
            resume=resume_training,
            pretrained=not resume_training,
            dropout=0.05,
            label_smoothing=0.05,
            seed=42,
            verbose=True,
            cache=False,
            save=True,
            val=True,
            save_period=10,
            box=7.5,
            cls=0.3,
            dfl=1.5,
            name=data_name,
            exist_ok=True  # 允许覆盖现有结果
        )

        print(f"训练完成! 结果保存在: {train_name_path}")

        # 验证模型
        print("开始验证模型...")
        metrics = model.val()
        print(f"验证结果 - mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")

    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback

        traceback.print_exc()

        # 尝试使用更简单的配置
        print("尝试使用基础配置重新训练...")
        try:
            model = YOLO('yolo11n.pt')
            results = model.train(
                data=data_path,
                epochs=50,
                imgsz=640,
                batch=8,
                device=device,
                name=data_name + "_basic"
            )
        except Exception as e2:
            print(f"基础训练也失败: {e2}")


# 模型测试函数
def test_model(model_path, test_images):
    """测试训练好的模型"""
    model = YOLO(model_path)

    results = model(test_images)

    for i, result in enumerate(results):
        # 显示结果
        result.show()

        # 保存结果
        result.save(filename=f'result_{i}.jpg')

        print(f"检测结果 {i}:")
        if result.boxes is not None and len(result.boxes) > 0:
            for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                class_name = model.names[int(cls)]
                print(f"  {class_name}: 置信度 {conf:.4f}, 位置 {box}")
        else:
            print("  未检测到目标")


if __name__ == '__main__':

    # test_model('runs/detect/egg_detection_v2/weights/best.pt', 'test_image.jpg')
    pass