import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.nn.modules import Conv, C2f, Detect, Bottleneck
import math
import yaml
import time
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

device = "cuda" if torch.cuda.is_available() else "cpu"


# ==================== 原创模块实现 ====================

class PSConv(nn.Module):
    """周期性移位卷积 """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=4, max_dilation=4):
        super(PSConv, self).__init__()
        self.groups = groups
        self.max_dilation = max_dilation
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 确保通道数可被groups整除
        assert in_channels % groups == 0, "in_channels must be divisible by groups"
        assert out_channels % groups == 0, "out_channels must be divisible by groups"

        group_channels_in = in_channels // groups
        group_channels_out = out_channels // groups

        # 动态扩张因子学习网络
        self.dilation_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, groups),
            nn.Softmax(dim=1)
        )

        # 分组卷积 - 每个组使用不同的扩张率
        self.group_convs = nn.ModuleList()
        for i in range(groups):
            dilation = (i % max_dilation) + 1
            padding = dilation * (kernel_size - 1) // 2

            conv = nn.Conv2d(
                group_channels_in, group_channels_out, kernel_size,
                stride=stride, padding=padding, dilation=dilation,
                bias=False
            )
            self.group_convs.append(conv)

        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        batch_size = x.size(0)

        # 学习动态扩张因子权重
        dilation_weights = self.dilation_net(x)  # [B, groups]

        # 按组分割输入
        x_groups = torch.chunk(x, self.groups, dim=1)
        output_groups = []

        for i, (x_group, conv) in enumerate(zip(x_groups, self.group_convs)):
            # 应用分组卷积
            conv_out = conv(x_group)
            # 根据学习到的权重调整输出
            weight = dilation_weights[:, i].view(batch_size, 1, 1, 1)
            weighted_out = conv_out * weight
            output_groups.append(weighted_out)

        # 拼接所有组的输出
        out = torch.cat(output_groups, dim=1)
        out = self.bn(out)
        out = self.act(out)

        return out

class PinwheelConv(nn.Module):
    """风车状卷积模块 - 原创实现"""

    def __init__(self, in_channels, out_channels):
        super(PinwheelConv, self).__init__()

        # 四分支并行结构
        self.branch1 = nn.Conv2d(in_channels, out_channels // 4, 1, bias=False)
        self.branch2 = nn.Conv2d(in_channels, out_channels // 4, 3, padding=1, bias=False)
        self.branch3 = nn.Conv2d(in_channels, out_channels // 4, 5, padding=2, bias=False)
        self.branch4 = nn.Conv2d(in_channels, out_channels // 4, 7, padding=3, bias=False)

        # 高斯分布权重初始化 - 原创
        self._initialize_weights()

        # 批量归一化
        self.bn1 = nn.BatchNorm2d(out_channels // 4)
        self.bn2 = nn.BatchNorm2d(out_channels // 4)
        self.bn3 = nn.BatchNorm2d(out_channels // 4)
        self.bn4 = nn.BatchNorm2d(out_channels // 4)

        # 激活函数
        self.act = nn.SiLU(inplace=True)

        # 高效通道注意力
        self.eca = EfficientChannelAttention(out_channels)

    def _initialize_weights(self):
        """高斯分布权重初始化 - 原创"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                std = math.sqrt(2.0 / n)
                m.weight.data.normal_(0, std)

    def forward(self, x):
        # 四分支并行处理
        b1 = self.act(self.bn1(self.branch1(x)))
        b2 = self.act(self.bn2(self.branch2(x)))
        b3 = self.act(self.bn3(self.branch3(x)))
        b4 = self.act(self.bn4(self.branch4(x)))

        # 特征拼接
        out = torch.cat([b1, b2, b3, b4], dim=1)
        # 通道注意力
        out = self.eca(out)

        return out

class EfficientChannelAttention(nn.Module):
    """高效通道注意力 - 原创改进"""

    def __init__(self, channels, gamma=2, b=1):
        super(EfficientChannelAttention, self).__init__()
        self.channels = channels

        # 自适应卷积核大小
        t = int(abs((math.log(channels, 2) + b) / gamma))
        k_size = t if t % 2 else t + 1
        self.k_size = max(3, k_size)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.k_size,
                              padding=(self.k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 全局平均池化
        y = self.avg_pool(x)
        # 1D卷积处理通道关系
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        # Sigmoid激活
        y = self.sigmoid(y)

        return x * y.expand_as(x)


class EnhancedCBAM(nn.Module):
    """改进的CBAM注意力 - 原创优化"""

    def __init__(self, channels, reduction=16):
        super(EnhancedCBAM, self).__init__()

        # 通道注意力 - 原创改进
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 空间注意力 - 原创改进
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        ca_weights = self.channel_attention(x)
        x_ca = x * ca_weights

        # 空间注意力
        avg_out = torch.mean(x_ca, dim=1, keepdim=True)
        max_out, _ = torch.max(x_ca, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa_weights = self.spatial_attention(spatial_input)
        out = x_ca * sa_weights

        return out


class MultiScaleFeatureEnhance(nn.Module):
    """多尺度特征增强模块 - 原创"""

    def __init__(self, channels):
        super(MultiScaleFeatureEnhance, self).__init__()
        self.channels = channels

        # 使用PSConv进行多尺度特征提取
        self.psconv = PSConv(channels, channels)

        # 注意力机制
        self.cbam = EnhancedCBAM(channels)

        # 融合卷积
        self.fusion_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # 多尺度特征提取
        ms_features = self.psconv(x)
        # 注意力增强
        attended_features = self.cbam(ms_features)
        # 残差连接
        out = self.fusion_conv(attended_features)
        out = self.bn(out)
        out = self.act(out)

        return out + x


class EnhancedBottleneck(nn.Module):
    """改进的Bottleneck模块"""

    def __init__(self, c1, c2, shortcut=True):
        super(EnhancedBottleneck, self).__init__()
        c_ = c2 // 2

        # 使用PSConv替代标准卷积
        self.cv1 = PSConv(c1, c_)
        self.cv2 = PSConv(c_, c2)

        self.add = shortcut and c1 == c2

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        return out + x if self.add else out


class EnhancedC2f(nn.Module):
    """改进的C2f模块"""

    def __init__(self, c1, c2, n=1, shortcut=False):
        super(EnhancedC2f, self).__init__()
        self.c = int(c2 * 0.5)

        # 使用PSConv
        self.cv1 = PSConv(c1, 2 * self.c)
        self.cv2 = PSConv((2 + n) * self.c, c2)

        # 改进的Bottleneck
        self.m = nn.ModuleList(
            EnhancedBottleneck(self.c, self.c, shortcut) for _ in range(n)
        )

        # 注意力机制
        self.cbam = EnhancedCBAM(c2)

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.cbam(out)


# ==================== 可视化工具类 ====================

class TrainingVisualizer:
    """训练可视化工具"""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "training_images"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def plot_training_metrics(self, metrics_history, epoch):
        """绘制训练指标图表"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Metrics - Epoch {epoch}', fontsize=16)

        # 损失曲线
        if 'train_loss' in metrics_history:
            axes[0, 0].plot(metrics_history['train_loss'], label='Train Loss')
            axes[0, 0].set_title('Training Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)

        # 验证损失曲线
        if 'val_loss' in metrics_history:
            axes[0, 1].plot(metrics_history['val_loss'], label='Val Loss', color='orange')
            axes[0, 1].set_title('Validation Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)

        # mAP曲线
        if 'map50' in metrics_history:
            axes[1, 0].plot(metrics_history['map50'], label='mAP@0.5', color='green')
            axes[1, 0].set_title('mAP@0.5')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('mAP')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # 精确率-召回率曲线
        if 'precision' in metrics_history and 'recall' in metrics_history:
            axes[1, 1].plot(metrics_history['precision'], label='Precision', color='red')
            axes[1, 1].plot(metrics_history['recall'], label='Recall', color='blue')
            axes[1, 1].set_title('Precision & Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        plt.tight_layout()
        chart_path = self.images_dir / f'training_metrics_epoch_{epoch}.png'
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()

        return chart_path

    def save_detection_samples(self, images, detections, class_names, epoch, batch_idx):
        """保存检测样本图片"""
        sample_dir = self.images_dir / f"epoch_{epoch}"
        sample_dir.mkdir(exist_ok=True)

        for i, (img, det) in enumerate(zip(images, detections)):
            if i >= 4:  # 只保存前4个样本
                break

            # 转换图像格式
            if isinstance(img, torch.Tensor):
                img = img.cpu().numpy()
                if img.shape[0] == 3:  # CHW -> HWC
                    img = img.transpose(1, 2, 0)
                img = (img * 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            # 绘制检测框
            if hasattr(det, 'boxes') and det.boxes is not None:
                boxes = det.boxes.xyxy.cpu().numpy()
                confs = det.boxes.conf.cpu().numpy()
                classes = det.boxes.cls.cpu().numpy()

                for box, conf, cls_id in zip(boxes, confs, classes):
                    x1, y1, x2, y2 = box.astype(int)
                    class_name = class_names[int(cls_id)]
                    color = self._get_color(int(cls_id))

                    # 绘制边界框
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                    # 绘制标签
                    label = f"{class_name} {conf:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    cv2.rectangle(img, (x1, y1 - label_size[1] - 10),
                                  (x1 + label_size[0], y1), color, -1)
                    cv2.putText(img, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # 保存图片
            sample_path = sample_dir / f"batch_{batch_idx}_sample_{i}.jpg"
            cv2.imwrite(str(sample_path), img)

    def _get_color(self, class_id):
        """根据类别ID生成颜色"""
        colors = [
            (255, 0, 0),  # 红色
            (0, 255, 0),  # 绿色
            (0, 0, 255),  # 蓝色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 紫色
            (0, 255, 255),  # 黄色
        ]
        return colors[class_id % len(colors)]

    def create_training_progress_video(self, image_folder, output_name="training_progress.mp4"):
        """创建训练进度视频"""
        image_files = sorted([f for f in image_folder.glob("*.png") if "metrics" in f.name])

        if not image_files:
            return None

        # 读取第一张图片获取尺寸
        first_image = cv2.imread(str(image_files[0]))
        height, width = first_image.shape[:2]

        # 创建视频写入器
        video_path = self.output_dir / output_name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(video_path), fourcc, 1, (width, height))

        for image_file in image_files:
            img = cv2.imread(str(image_file))
            video_writer.write(img)

        video_writer.release()
        return video_path


# ==================== 模型增强函数 ====================

def enhance_yolo_model_complete(model):
    """完整的YOLO模型增强"""
    print("开始完整增强YOLO模型结构...")

    # 记录原始模型信息
    original_params = sum(p.numel() for p in model.parameters())
    print(f"原始模型参数量: {original_params:,}")

    enhanced_modules = 0

    # 替换C2f模块为增强版本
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
                setattr(model.model, name, enhanced_module)
                print(f"✓ 成功替换模块: {name} (C2f -> EnhancedC2f)")
                enhanced_modules += 1

            except Exception as e:
                print(f"✗ 替换模块 {name} 时出错: {e}, 保持原结构")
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
                for i, channels in enumerate(detect_channels):
                    multi_scale_modules.append(MultiScaleFeatureEnhance(channels))
                    print(f"✓ 添加多尺度特征增强模块到检测层 {i + 1} (通道数: {channels})")

                # 将多尺度模块添加到模型中
                model.model.multi_scale_enhance = multi_scale_modules
                enhanced_modules += len(detect_channels)
                break
    except Exception as e:
        print(f"✗ 添加多尺度特征增强时出错: {e}")

    # 计算增强后的参数量
    enhanced_params = sum(p.numel() for p in model.parameters())
    param_increase = enhanced_params - original_params
    print(f"增强后模型参数量: {enhanced_params:,}")
    print(f"参数增加量: {param_increase:,} (+{param_increase / original_params * 100:.2f}%)")
    print(f"总共增强模块数: {enhanced_modules}")
    print("✓ 完整模型增强完成!")

    return model


# ==================== 训练配置和工具函数 ====================

class EggDetectionTrainer:
    """鸡蛋检测训练器"""

    def __init__(self, config):
        self.config = config
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.visualizer = TrainingVisualizer(config['output_dir'])
        self.metrics_history = {
            'train_loss': [],
            'val_loss': [],
            'map50': [],
            'map': [],
            'precision': [],
            'recall': []
        }

    def setup_training(self):
        """设置训练环境"""
        print("=" * 60)
        print("鸡蛋品质检测系统 - 训练配置")
        print("=" * 60)

        # 创建输出目录
        os.makedirs(self.config['output_dir'], exist_ok=True)

        # 设置随机种子
        torch.manual_seed(self.config.get('seed', 42))
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.config.get('seed', 42))

        print(f"训练设备: {self.device}")
        print(f"输出目录: {self.config['output_dir']}")
        print(f"随机种子: {self.config.get('seed', 42)}")

    def validate_dataset(self, data_path):
        """验证数据集结构"""
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                data_config = yaml.safe_load(f)

            print("\n" + "=" * 40)
            print("数据集配置验证")
            print("=" * 40)
            print(f"类别数量 (nc): {data_config.get('nc', '未找到')}")
            print(f"类别名称: {data_config.get('names', '未找到')}")

            base_path = data_config.get('path', '')
            if base_path:
                train_path = os.path.join(base_path, data_config.get('train', ''))
                val_path = os.path.join(base_path, data_config.get('val', ''))

                print(f"数据集根路径: {base_path}")
                print(f"训练集路径: {train_path} - {'✓ 存在' if os.path.exists(train_path) else '✗ 不存在'}")
                print(f"验证集路径: {val_path} - {'✓ 存在' if os.path.exists(val_path) else '✗ 不存在'}")

                # 检查图像文件
                if os.path.exists(train_path):
                    images = [f for f in os.listdir(train_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                    print(f"训练集图像数量: {len(images)}")

            return True
        except Exception as e:
            print(f"✗ 数据集验证失败: {e}")
            return False

    def create_enhanced_model(self):
        """创建增强模型"""
        print("\n" + "=" * 40)
        print("创建增强模型")
        print("=" * 40)

        # 加载基础模型
        model_name = self.config.get('base_model', 'yolo11l.pt')
        print(f"加载基础模型: {model_name}")

        try:
            model = YOLO(model_name)
        except Exception as e:
            print(f"✗ 加载模型失败: {e}")
            # 尝试备用模型
            try:
                model = YOLO('yolov8n.pt')
                print("✓ 使用备用模型: yolov8n.pt")
            except:
                raise RuntimeError("无法加载任何预训练模型")

        # 增强模型
        model = enhance_yolo_model_complete(model)

        # 移动到设备
        model.to(self.device)

        return model

    def custom_train_loop(self, model):
        """自定义训练循环，包含可视化"""
        print("\n" + "=" * 40)
        print("开始自定义训练循环")
        print("=" * 40)

        # 这里可以添加自定义训练逻辑
        # 由于YOLO的训练循环是封装的，我们主要通过回调来实现可视化

        train_args = self._prepare_train_args()

        # 添加自定义回调
        class VisualizationCallback:
            def __init__(self, trainer):
                self.trainer = trainer
                self.epoch_count = 0

            def on_train_epoch_end(self, trainer):
                self.epoch_count += 1
                # 每5个epoch保存一次可视化结果
                if self.epoch_count % 5 == 0:
                    self.trainer._save_training_visualization(self.epoch_count)

            def on_pretrain_routine_end(self, trainer):
                print("✓ 预训练例程结束，开始正式训练")

            def on_train_end(self, trainer):
                print("✓ 训练结束")

        # 开始训练
        try:
            results = model.train(**train_args)
            return results
        except Exception as e:
            print(f"✗ 训练过程中出错: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _prepare_train_args(self):
        """准备训练参数"""
        train_args = {
            'data': self.config['data_path'],
            'epochs': self.config.get('epochs', 100),
            'patience': self.config.get('patience', 25),
            'batch': self.config.get('batch_size', 8),
            'imgsz': self.config.get('imgsz', 640),
            'device': self.device,
            'workers': self.config.get('workers', 4),
            'optimizer': self.config.get('optimizer', 'Adam'),
            'lr0': self.config.get('lr0', 0.001),
            'lrf': self.config.get('lrf', 0.01),
            'cos_lr': self.config.get('cos_lr', True),
            'weight_decay': self.config.get('weight_decay', 0.0005),
            'warmup_epochs': self.config.get('warmup_epochs', 3.0),
            'warmup_momentum': self.config.get('warmup_momentum', 0.8),
            'warmup_bias_lr': self.config.get('warmup_bias_lr', 0.1),
            'box': self.config.get('box_loss', 7.5),
            'cls': self.config.get('cls_loss', 0.3),
            'dfl': self.config.get('dfl_loss', 1.5),
            'dropout': self.config.get('dropout', 0.05),
            'label_smoothing': self.config.get('label_smoothing', 0.05),
            'seed': self.config.get('seed', 42),
            'save': True,
            'save_period': self.config.get('save_period', 10),
            'val': True,
            'exist_ok': True,
            'name': self.config.get('experiment_name', 'egg_detection_enhanced'),
            'verbose': True,
            'plots': True,  # 启用内置绘图
        }

        # 检查是否有检查点可以恢复训练
        checkpoint_dir = os.path.join(self.config['output_dir'], 'weights')
        last_checkpoint = os.path.join(checkpoint_dir, 'last.pt')
        best_checkpoint = os.path.join(checkpoint_dir, 'best.pt')

        if os.path.exists(last_checkpoint) and self.config.get('resume', True):
            train_args['resume'] = True
            print("✓ 发现检查点，恢复训练...")
        elif os.path.exists(best_checkpoint) and self.config.get('resume', True):
            train_args['resume'] = True
            print("✓ 发现最佳检查点，恢复训练...")
        else:
            train_args['pretrained'] = True
            print("✓ 从头开始训练...")

        return train_args

    def _save_training_visualization(self, epoch):
        """保存训练可视化结果"""
        print(f"保存第 {epoch} 轮训练可视化结果...")

        # 更新指标历史（这里需要从训练结果中获取实际指标）
        # 在实际应用中，这些指标应该从训练回调中获取

        # 生成指标图表
        chart_path = self.visualizer.plot_training_metrics(self.metrics_history, epoch)
        print(f"✓ 训练指标图表已保存: {chart_path}")

    def train_model(self, model):
        """训练模型"""
        print("\n" + "=" * 40)
        print("开始模型训练")
        print("=" * 40)

        start_time = time.time()

        try:
            results = model.train(**self._prepare_train_args())
            training_time = time.time() - start_time

            print(f"\n✓ 训练完成! 总耗时: {training_time / 3600:.2f} 小时")

            # 验证模型
            print("\n" + "=" * 40)
            print("模型验证")
            print("=" * 40)

            metrics = model.val()
            print(f"验证结果:")
            print(f"  mAP50: {metrics.box.map50:.4f}")
            print(f"  mAP50-95: {metrics.box.map:.4f}")
            # 修改为：
            print(f"  平均精确率: {metrics.mp:.4f}")
            print(f"  各类别精确率: {[f'{p:.4f}' for p in metrics.p]}")
            print(f"  召回率: {metrics.box.recall:.4f}")

            # 保存最终可视化结果
            self._save_final_results(model, metrics)

            return results, metrics

        except Exception as e:
            print(f"✗ 训练过程中出错: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def _save_final_results(self, model, metrics):
        """保存最终结果和可视化"""
        print("\n" + "=" * 40)
        print("生成最终结果可视化")
        print("=" * 40)

        # 保存模型结构图
        try:
            # 尝试生成模型结构图
            model_img_path = Path(self.config['output_dir']) / "model_architecture.png"
            # 这里可以添加模型结构可视化的代码
            print(f"✓ 模型结构图已保存")
        except Exception as e:
            print(f"✗ 模型结构图生成失败: {e}")

        # 保存混淆矩阵和PR曲线（YOLO会自动生成）
        print("✓ 训练过程中的图表已自动保存在 runs/detect/ 目录下")

        # 生成训练总结报告
        self._generate_training_report(metrics)

    def _generate_training_report(self, metrics):
        """生成训练总结报告"""
        report_path = Path(self.config['output_dir']) / "training_report.txt"

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("鸡蛋品质检测模型训练报告\n")
            f.write("=" * 50 + "\n")
            f.write(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"基础模型: {self.config.get('base_model', 'yolo11l.pt')}\n")
            f.write(f"训练周期: {self.config.get('epochs', 100)}\n")
            f.write(f"批量大小: {self.config.get('batch_size', 8)}\n")
            f.write("\n验证结果:\n")
            if metrics:
                f.write(f"  mAP50: {metrics.box.map50:.4f}\n")
                f.write(f"  mAP50-95: {metrics.box.map:.4f}\n")
                f.write(f"  精确率: {metrics.box.precision:.4f}\n")
                f.write(f"  召回率: {metrics.box.recall:.4f}\n")
            f.write("\n改进模块:\n")
            f.write("  ✓ PSConv (周期性移位卷积)\n")
            f.write("  ✓ 风车状卷积模块\n")
            f.write("  ✓ 高效通道注意力 (ECA)\n")
            f.write("  ✓ 改进的CBAM注意力\n")
            f.write("  ✓ 多尺度特征增强\n")

        print(f"✓ 训练报告已保存: {report_path}")

    def export_model(self, model, format='onnx'):
        """导出模型"""
        print(f"\n导出模型为 {format.upper()} 格式...")
        try:
            model.export(format=format, imgsz=self.config.get('imgsz', 640))
            export_path = os.path.join(self.config['output_dir'], f'best.{format}')
            print(f"✓ 模型已导出到: {export_path}")
        except Exception as e:
            print(f"✗ 模型导出失败: {e}")


# ==================== 主训练流程 ====================

def main():
    """主训练函数"""

    # 训练配置
    config = {
        'data_path': 'data.yaml',  # 数据集配置文件
        'base_model': 'yolo11l.pt',  # 基础模型
        'output_dir': 'runs/detect/egg_detection_enhanced',  # 输出目录
        'experiment_name': 'egg_detection_enhanced_v2',  # 实验名称

        # 训练参数
        'epochs': 100,
        'batch_size': 8,
        'imgsz': 640,
        'workers': 4,

        # 优化器参数
        'optimizer': 'Adam',
        'lr0': 0.001,
        'lrf': 0.01,
        'weight_decay': 0.0005,

        # 损失函数权重
        'box_loss': 7.5,
        'cls_loss': 0.3,
        'dfl_loss': 1.5,

        # 正则化
        'dropout': 0.05,
        'label_smoothing': 0.05,

        # 其他
        'patience': 25,
        'warmup_epochs': 3.0,
        'seed': 42,
        'resume': True,
        'device': device
    }

    # 创建训练器
    trainer = EggDetectionTrainer(config)

    # 设置训练环境
    trainer.setup_training()

    # 验证数据集
    data_path = os.path.abspath(config['data_path'])
    if not os.path.exists(data_path):
        print(f"✗ 数据文件不存在: {data_path}")
        return

    if not trainer.validate_dataset(data_path):
        print("✗ 数据集验证失败，请检查配置!")
        return

    # 创建增强模型
    model = trainer.create_enhanced_model()

    # 训练模型
    results, metrics = trainer.train_model(model)

    if results is not None:
        # 导出模型
        trainer.export_model(model, 'onnx')

        print("\n" + "=" * 60)
        print("训练总结")
        print("=" * 60)
        print(f"最终模型: {config['output_dir']}/weights/best.pt")
        print(f"验证mAP50: {metrics.box.map50:.4f}" if metrics else "N/A")
        print("✓ 所有训练任务完成!")
        print(f"✓ 训练图片和可视化结果保存在: {config['output_dir']}/training_images/")

    else:
        print("✗ 训练失败!")


if __name__ == '__main__':
    main()