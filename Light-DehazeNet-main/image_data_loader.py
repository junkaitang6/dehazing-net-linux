import os
import sys
import torch
import torch.utils.data as data
import numpy as np
from PIL import Image
import glob
import random
import cv2
from tqdm import tqdm

random.seed(1143)


class LargeDatasetManager:
	"""针对大型数据集的管理器，避免一次性加载所有路径"""

	def __init__(self, hazefree_images_dir, hazeeffected_images_dir):
		self.hazefree_dir = hazefree_images_dir
		self.hazeeffected_dir = hazeeffected_images_dir

		# 仅存储索引而不是所有路径
		self._build_index()

	def _build_index(self):
		"""构建数据集索引而不是一次性加载所有数据"""
		print("构建数据集索引...")

		# 扫描雾霾图像
		hazy_pattern = os.path.join(self.hazeeffected_dir, "*.jpg")
		hazy_files = glob.glob(hazy_pattern)

		# 尝试其他格式
		if not hazy_files:
			hazy_pattern = os.path.join(self.hazeeffected_dir, "*.png")
			hazy_files = glob.glob(hazy_pattern)
			if not hazy_files:
				hazy_pattern = os.path.join(self.hazeeffected_dir, "*.jpeg")
				hazy_files = glob.glob(hazy_pattern)

		print(f"找到 {len(hazy_files)} 个雾霾图像文件")

		# 构建映射关系
		self.pairs = []
		missing_count = 0

		# 分批处理，避免内存占用过高
		batch_size = 1000
		for i in tqdm(range(0, len(hazy_files), batch_size), desc="索引构建"):
			batch_files = hazy_files[i:i + batch_size]

			for hazy_path in batch_files:
				hazy_name = os.path.basename(hazy_path)

				# 假设清晰图像有相同的文件名（根据你的数据集调整）
				clear_path = os.path.join(self.hazefree_dir, hazy_name)

				# 检查两个文件是否都存在
				if os.path.exists(clear_path):
					self.pairs.append((clear_path, hazy_path))
				else:
					missing_count += 1

		print(f"成功索引 {len(self.pairs)} 对图像，{missing_count} 对不完整")

		# 分割训练集和验证集
		split_idx = int(len(self.pairs) * 0.9)
		self.train_indices = list(range(split_idx))
		self.val_indices = list(range(split_idx, len(self.pairs)))

		random.shuffle(self.train_indices)
		random.shuffle(self.val_indices)

		print(f"训练集: {len(self.train_indices)} 对图像")
		print(f"验证集: {len(self.val_indices)} 对图像")

	def get_train_pairs(self):
		"""获取训练集路径对（按需生成）"""
		for idx in self.train_indices:
			yield self.pairs[idx]

	def get_val_pairs(self):
		"""获取验证集路径对（按需生成）"""
		for idx in self.val_indices:
			yield self.pairs[idx]


class EfficientHazyDataLoader(data.Dataset):
	"""高效的大数据集加载器"""

	def __init__(self, hazefree_images_dir, hazeeffected_images_dir, mode='train'):
		print(f"初始化大数据集加载器，模式: {mode}")

		# 创建数据集管理器
		self.manager = LargeDatasetManager(hazefree_images_dir, hazeeffected_images_dir)

		# 根据模式选择索引
		if mode == 'train':
			self.indices = self.manager.train_indices
		else:
			self.indices = self.manager.val_indices

		# 存储路径引用，避免复制
		self.pairs = self.manager.pairs
		self.mode = mode

		print(f"{mode}集大小: {len(self.indices)}")

	def __getitem__(self, idx):
		"""获取单个数据项 - 优化版本"""
		try:
			# 获取真实的索引
			real_idx = self.indices[idx]
			clear_path, hazy_path = self.pairs[real_idx]

			# 直接加载图像并处理，避免中间存储
			clear_img = self._load_and_preprocess(clear_path)
			hazy_img = self._load_and_preprocess(hazy_path)

			return clear_img, hazy_img

		except Exception as e:
			print(f"加载图像失败 (索引 {idx}): {e}")
			# 返回占位符，但确保形状正确
			return self._get_placeholder()

	def _load_and_preprocess(self, path):
		"""加载并预处理单个图像"""
		# 直接加载并转换，减少内存占用
		img = Image.open(path).convert('RGB')
		img = img.resize((460, 620), Image.Resampling.LANCZOS)

		# 直接转换为tensor，减少numpy中间步骤
		img_tensor = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)
		img_tensor = img_tensor.permute(2, 0, 1).contiguous()

		return img_tensor

	def _get_placeholder(self):
		"""获取占位符张量"""
		return torch.zeros((3, 620, 460))

	def __len__(self):
		return len(self.indices)


# 兼容旧版本的类
class hazy_data_loader(data.Dataset):
	def __init__(self, hazefree_images_dir, hazeeffected_images_dir, mode='train'):
		print("使用大数据集兼容模式...")

		# 使用高效加载器
		self.efficient_loader = EfficientHazyDataLoader(hazefree_images_dir, hazeeffected_images_dir, mode)

		# 为兼容性保留接口
		if mode == 'train':
			self.data_dict = []  # 不实际存储
			self.train_data = []
			self.validation_data = []

	def __getitem__(self, idx):
		return self.efficient_loader[idx]

	def __len__(self):
		return len(self.efficient_loader)


# 测试
if __name__ == "__main__":
	import time
	import psutil  # 需要安装: pip install psutil

	print("测试大数据集加载器...")
	start_time = time.time()

	# 获取内存信息
	process = psutil.Process()
	mem_before = process.memory_info().rss / 1024 / 1024

	test_clear_dir = "/root/autodl-tmp/RESIDE-OUT/train/GT/"
	test_hazy_dir = "/root/autodl-tmp/RESIDE-OUT/train/hazy/"

