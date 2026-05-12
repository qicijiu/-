# ApiConfigManager.py
import json
import os
import sys


class ApiConfigManager:
    """API配置管理器"""

    def __init__(self, config_file=None):
        # 如果没有指定配置文件，使用默认路径
        if config_file is None:
            # 获取当前脚本所在目录
            if getattr(sys, 'frozen', False):
                # 如果是打包后的可执行文件
                base_path = os.path.dirname(sys.executable)
            else:
                # 如果是Python脚本
                base_path = os.path.dirname(os.path.abspath(__file__))

            self.config_file = os.path.join(base_path, "api_config.json")
        else:
            self.config_file = config_file

        print(f"配置文件路径: {self.config_file}")

    def on_provider_changed(self, provider):
        """根据选择的提供商自动填充配置"""
        presets = {
            "Qwen-VL-Plus (默认)": {
                "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "model": "qwen-vl-plus",
                "timeout": 30,
                "max_tokens": 500
            },
            "OpenAI": {
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4-vision-preview",
                "timeout": 30,
                "max_tokens": 500
            },
            "自定义API": {
                "base_url": "",
                "model": "",
                "timeout": 30,
                "max_tokens": 500
            }
        }

        preset = presets.get(provider, {})
        self.base_url_input.setText(preset.get("base_url", ""))
        self.model_input.setText(preset.get("model", ""))
        self.timeout_input.setText(str(preset.get("timeout", 30)))
        self.max_tokens_input.setText(str(preset.get("max_tokens", 500)))

    def save_config(self, config_data):
        """保存配置到JSON文件"""
        try:
            # 确保配置目录存在
            config_dir = os.path.dirname(self.config_file)
            if config_dir and not os.path.exists(config_dir):
                os.makedirs(config_dir, exist_ok=True)
                print(f"创建配置目录: {config_dir}")

            # 保存配置
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, ensure_ascii=False, indent=2)

            print(f"配置保存成功: {self.config_file}")
            return True

        except Exception as e:
            print(f"保存配置失败: {e}")
            return False

    def load_config(self):
        """从JSON文件加载配置"""
        try:
            if not os.path.exists(self.config_file):
                print(f"配置文件不存在，使用默认配置: {self.config_file}")
                return self.get_default_config()

            with open(self.config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)

            print(f"配置加载成功: {self.config_file}")

            # 确保配置包含所有必要字段
            default_config = self.get_default_config()
            for key, value in default_config.items():
                if key not in config:
                    config[key] = value

            return config

        except Exception as e:
            print(f"加载配置失败: {e}，使用默认配置")
            return self.get_default_config()

    def get_default_config(self):
        """获取默认配置"""
        return {
            "provider": "Qwen-VL-Plus (默认)",
            "api_key": "",
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            "model": "qwen-vl-plus",
            "timeout": 30,
            "max_tokens": 500
        }

    def config_exists(self):
        """检查配置文件是否存在"""
        return os.path.exists(self.config_file)

    def delete_config(self):
        """删除配置文件"""
        try:
            if os.path.exists(self.config_file):
                os.remove(self.config_file)
                print(f"配置已删除: {self.config_file}")
                return True
        except Exception as e:
            print(f"删除配置失败: {e}")
        return False

    def get_config_path(self):
        """获取配置文件路径"""
        return self.config_file