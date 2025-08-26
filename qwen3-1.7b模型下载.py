from modelscope import snapshot_download
import os

# 指定下载路径
download_path = "model"

# 确保目录存在
os.makedirs(download_path, exist_ok=True)

print(f"开始下载模型到: {download_path}")
try:
    # 下载模型
    model_dir = snapshot_download(
        'Qwen/Qwen3-1.7B',
        cache_dir=download_path,
        revision='master'  # 指定分支或版本
    )
    print(f"模型下载完成! 保存到: {model_dir}")
except Exception as e:
    print(f"下载失败: {e}")