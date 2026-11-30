# -*- coding: utf-8 -*-
"""
Created on Tue Sep 22 17:31:43 2026

@author: Sun
"""

# -*- coding: utf-8 -*-
"""
Created on Sat Sep 19 11:17:02 2026

@author: Sun
"""

# -*- coding: utf-8 -*-
"""
Deep SVDD for Landslide4Sense with Terrain Prior & Feature-Channel Attention
Corrected complete version based on the original program.

Main framework intentionally preserved:
    Data loading
      -> Autoencoder pre-training on normal training samples
      -> Deep-SVDD-style supervised anomaly-distance training
      -> Validation-set threshold selection
      -> Optional one-time final Test evaluation
      -> Scientific metrics and visualizations

Important scientific note:
    The SVDD stage uses BOTH normal and anomaly labels in its loss. Therefore this
    implementation is NOT a classical fully-unsupervised one-class Deep SVDD.
    It is more accurately described as a supervised / semi-supervised
    Deep-SVDD-style anomaly detection model.
"""

import os
import gc
import csv
import copy
import time
import hashlib
import platform
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
    precision_recall_curve,
    average_precision_score,
    ConfusionMatrixDisplay,
)
from sklearn.manifold import TSNE


# =============================================================================
# 1. Reproducibility
# =============================================================================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


# =============================================================================
# 2. Plot style
# =============================================================================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 600
plt.rcParams['savefig.bbox'] = 'tight'


# =============================================================================
# 3. Configuration
# =============================================================================
class Config:
    # ------------------------- Data -------------------------
    data_root = r"D:\滑坡所有数据\landslide train"
    img_size = 128
    in_channels = 14

    # IMPORTANT: the model assumes these two channels are DEM and Slope.
    # Keep (-2, -1) only if your H5 channel order really has DEM/Slope last.
    terrain_channel_indices = (-2, -1)

    # Do NOT silently call the last three channels RGB because the last two are
    # assumed to be DEM/Slope. If true RGB indices are known, e.g. (3, 2, 1),
    # put them here. None -> show channels 0/1/2 only as "Pseudo-RGB".
    rgb_indices = None

    # Mask binarization and image-level label definition.
    # First: pixel is positive if raw mask value > 0.05.
    # Then: image is Landslide if positive-pixel ratio > 5%.
    # This keeps the ORIGINAL 5% task rule but makes it robust to 0/1 vs 0/255 masks.
    mask_pixel_threshold = 0.05
    landslide_area_ratio_threshold = 0.05

    # Exact cross-split leakage audit. This catches exact duplicated image arrays,
    # even if the files were renamed. It cannot detect neighboring crops from the
    # same scene unless you additionally enforce scene-level splitting upstream.
    check_exact_content_leakage = True
    strict_leakage_check = True
    # Same filename/stem across different split directories is only a warning.
    # It is NOT sufficient evidence of leakage because different images can legitimately
    # share the same basename. Only exact-content overlap is treated as fatal by default.
    block_on_same_stem = False

    # ------------------------- Model -------------------------
    latent_dim = 512
    dim_h = 64

    # Previously defined but not used. Now actually applied before the latent FC.
    # This is a modest regularization term; tune ONLY on validation data.
    dropout_rate = 0.10

    # ------------------------- Autoencoder -------------------------
    batch_size = 16
    epochs_ae = 30
    lr_ae = 3e-4
    weight_decay = 5e-5
    slope_weight = 15.0
    gdl_weight = 0.3
    terrain_loss_weight = 0.2
    patience_ae = 10

    # Explicitly zero means NO extra terrain-prior weighting in reconstruction MSE.
    # The terrain branch is still trained by terrain_supervision_loss and enters z.
    terrain_recon_weight_factor = 0.0

    # ------------------------- Deep SVDD -------------------------
    epochs_svdd = 25
    lr_svdd = 1e-4
    svdd_lambda = 0.6
    svdd_margin = 2.0
    patience_svdd = 15
    center_epsilon = 0.05

    # Validation operating point: require at least this landslide recall when possible.
    target_recall = 0.85

    # ------------------------- Runtime / Test policy -------------------------
    preload_to_ram = True

    # IMPORTANT SCIENTIFIC SAFEGUARD:
    # False = development mode, Test is NOT evaluated at all.
    # Change to True ONLY after architecture/hyperparameters are frozen and you are
    # ready for the one-time final independent test.
    enable_final_test = False

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = "./deep_svdd_fixed"


config = Config()
os.makedirs(config.save_dir, exist_ok=True)


# =============================================================================
# 4. Low-level data helpers
# =============================================================================
def normalize_channel_indices(indices, n_channels):
    """Convert negative channel indices to non-negative indices and validate them."""
    out = []
    for idx in indices:
        j = idx if idx >= 0 else n_channels + idx
        if j < 0 or j >= n_channels:
            raise IndexError(f"通道索引 {idx} 越界；当前通道数={n_channels}")
        out.append(j)
    return tuple(out)


def read_h5_image(img_path):
    with h5py.File(img_path, 'r') as f:
        if 'img' not in f:
            raise KeyError(f"{img_path} 中不存在键 'img'")
        image = f['img'][:]
    return image.astype(np.float32, copy=False)


def read_h5_mask_raw(mask_path):
    with h5py.File(mask_path, 'r') as f:
        if 'mask' not in f:
            raise KeyError(f"{mask_path} 中不存在键 'mask'")
        return f['mask'][:]


def binarize_mask(mask_raw):
    """
    Robust mask binarization.
    Works consistently for common 0/1, probability-like 0..1, and 0/255 masks.
    """
    mask_raw = np.asarray(mask_raw)
    return (mask_raw > config.mask_pixel_threshold).astype(np.float32)


def image_label_from_mask(mask_raw):
    """
    Preserve the original image-level rule explicitly:
        positive pixel ratio > 5% -> Landslide(1), otherwise Normal(0).
    """
    mask_bin = binarize_mask(mask_raw)
    positive_ratio = float(mask_bin.mean())
    label = int(positive_ratio > config.landslide_area_ratio_threshold)
    return label, positive_ratio, mask_bin


def prepare_image_shape(image):
    """Convert HWC to CHW if needed and validate channel count."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError(f"图像维度必须为3维，实际 shape={image.shape}")

    if image.shape[0] == config.in_channels:
        return image
    if image.shape[-1] == config.in_channels:
        return image.transpose(2, 0, 1)

    raise ValueError(
        f"无法识别14通道维度：shape={image.shape}, expected channels={config.in_channels}"
    )


def normalize_image_per_band(image):
    """Original per-image, per-band min-max normalization, implemented safely."""
    image = image.astype(np.float32, copy=True)
    for i in range(image.shape[0]):
        ch = image[i]
        ch_min = float(ch.min())
        ch_max = float(ch.max())
        if ch_max - ch_min > 1e-8:
            image[i] = (ch - ch_min) / (ch_max - ch_min)
        else:
            image[i].fill(0.0)
    return image


def resize_image_mask_if_needed(image, mask):
    if image.shape[1] == config.img_size and image.shape[2] == config.img_size:
        return image, mask
    zoom_factors = [1, config.img_size / image.shape[1], config.img_size / image.shape[2]]
    image = zoom(image, zoom_factors, order=1)
    mask = zoom(mask, zoom_factors[1:], order=0)
    return image.astype(np.float32), mask.astype(np.float32)


def array_digest(image):
    """Exact image-content SHA256; catches renamed exact duplicates across splits."""
    arr = np.ascontiguousarray(image)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode('utf-8'))
    h.update(str(arr.dtype).encode('utf-8'))
    h.update(arr.tobytes())
    return h.hexdigest()


# =============================================================================
# 5. Data collection + leakage audit
# =============================================================================
def collect_pairs(img_dir, anno_dir):
    pairs = []
    for filename in sorted(os.listdir(img_dir)):
        if filename.endswith('.h5') and 'image' in filename:
            img_path = os.path.join(img_dir, filename)
            mask_filename = filename.replace('image', 'mask')
            anno_path = os.path.join(anno_dir, mask_filename)
            if os.path.exists(anno_path):
                pairs.append((img_path, anno_path))

    valid_pairs = []
    labels = []
    positive_ratios = []
    raw_mask_ranges = []

    for img_path, anno_path in tqdm(pairs, desc=f"过滤无效样本: {Path(img_dir).name}"):
        try:
            mask_raw = read_h5_mask_raw(anno_path)
            label, positive_ratio, _ = image_label_from_mask(mask_raw)
            image = prepare_image_shape(read_h5_image(img_path))

            if np.all(image == 0):
                continue

            valid_pairs.append((img_path, anno_path))
            labels.append(label)
            positive_ratios.append(positive_ratio)
            raw_mask_ranges.append((float(np.min(mask_raw)), float(np.max(mask_raw))))
        except Exception as exc:
            print(f"[警告] 跳过损坏/不匹配样本: {img_path} | {exc}")

    imgs = [p[0] for p in valid_pairs]
    annos = [p[1] for p in valid_pairs]
    labels = np.asarray(labels, dtype=np.int64)

    if raw_mask_ranges:
        mins = [x[0] for x in raw_mask_ranges]
        maxs = [x[1] for x in raw_mask_ranges]
        print(
            f"  Mask原始范围概览: min∈[{min(mins):.4g},{max(mins):.4g}], "
            f"max∈[{min(maxs):.4g},{max(maxs):.4g}]"
        )
        print(
            f"  标签规则: 二值阈值>{config.mask_pixel_threshold}, "
            f"正像素比例>{config.landslide_area_ratio_threshold:.2%} => Landslide"
        )

    return imgs, annos, labels


def _pairwise_overlap_report(name_a, paths_a, name_b, paths_b):
    stems_a = {Path(p).stem: p for p in paths_a}
    stems_b = {Path(p).stem: p for p in paths_b}
    common_stems = sorted(set(stems_a) & set(stems_b))
    return common_stems


def audit_split_leakage(train_imgs, val_imgs, test_imgs):
    """
    Audit direct cross-split overlap.

    Evidence levels:
      1) same basename/stem across splits -> WARNING ONLY by default.
         Same names do not prove that image contents are the same.
      2) exact identical image-array SHA256 across splits -> DIRECT LEAKAGE.
         This is treated as fatal when strict_leakage_check=True.

    IMPORTANT:
    Even exact-content checks cannot detect neighboring patches / same scene / same
    geographic source leakage unless scene/tile/geographic IDs are available.
    """
    print("\n" + "=" * 70)
    print("开始 Train / Validation / Test 数据泄露审计...")

    splits = {
        'Train': train_imgs,
        'Validation': val_imgs,
        'Test': test_imgs,
    }

    warnings = []
    fatal_issues = []
    pairs = [('Train', 'Validation'), ('Train', 'Test'), ('Validation', 'Test')]

    # -------------------------------------------------------------------------
    # Level 1: filename/stem overlap. This is NOT proof of leakage.
    # -------------------------------------------------------------------------
    for a, b in pairs:
        overlap = _pairwise_overlap_report(a, splits[a], b, splits[b])
        if overlap:
            warnings.append((f'{a}-{b}', 'same_stem', len(overlap), overlap[:20]))
            print(
                f"⚠️ {a} / {b}: 发现 {len(overlap)} 个同名/同stem样本。"
                "这本身不能证明数据泄露，将继续进行图像内容SHA256核验。"
            )
            if config.block_on_same_stem:
                fatal_issues.append((f'{a}-{b}', 'same_stem', len(overlap), overlap[:20]))
        else:
            print(f"✓ {a} / {b}: 未发现同名stem重叠")

    # -------------------------------------------------------------------------
    # Level 2: exact image-content overlap. This IS direct leakage.
    # -------------------------------------------------------------------------
    exact_content_details = []
    if config.check_exact_content_leakage:
        print("正在计算图像内容 SHA256（逐张读取，不会把全部图像同时放入内存）...")
        hash_maps = {}
        for split_name, paths in splits.items():
            mapping = {}
            for path in tqdm(paths, desc=f"Hash {split_name}"):
                try:
                    image = prepare_image_shape(read_h5_image(path))
                    digest = array_digest(image)
                    mapping.setdefault(digest, []).append(path)
                except Exception as exc:
                    print(f"[警告] 哈希失败: {path} | {exc}")
            hash_maps[split_name] = mapping

        for a, b in pairs:
            common_hash = sorted(set(hash_maps[a]) & set(hash_maps[b]))
            if common_hash:
                examples = []
                for h in common_hash:
                    for pa in hash_maps[a][h]:
                        for pb in hash_maps[b][h]:
                            examples.append((pa, pb, h))
                exact_content_details.extend([(a, b, *e) for e in examples])
                fatal_issues.append(
                    (f'{a}-{b}', 'exact_content', len(common_hash), examples[:20])
                )
                print(
                    f"❌ {a} / {b}: 发现 {len(common_hash)} 组完全相同的图像内容。"
                    "这属于直接跨集合重复。"
                )
                for pa, pb, _ in examples[:5]:
                    print(f"   A: {pa}")
                    print(f"   B: {pb}")
            else:
                print(f"✓ {a} / {b}: 未发现完全相同的图像内容")

    audit_path = os.path.join(config.save_dir, 'data_leakage_audit.txt')
    csv_path = os.path.join(config.save_dir, 'exact_duplicate_pairs.csv')

    with open(audit_path, 'w', encoding='utf-8') as f:
        f.write('Train/Validation/Test leakage audit\n')
        f.write('=' * 70 + '\n')
        f.write('\n[WARNINGS: filename/stem overlap; not proof of leakage]\n')
        if warnings:
            for issue in warnings:
                f.write(repr(issue) + '\n')
        else:
            f.write('None.\n')

        f.write('\n[FATAL: exact image-content overlap]\n')
        exact_fatal = [x for x in fatal_issues if x[1] == 'exact_content']
        if exact_fatal:
            for issue in exact_fatal:
                f.write(repr(issue) + '\n')
        else:
            f.write('None.\n')

        f.write(
            '\nIMPORTANT: This audit cannot detect neighboring patches / same-scene / '
            'same-geographic-source leakage without explicit scene or geographic IDs.\n'
        )

    # Export every exact duplicate pair so the user can directly locate and fix files.
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['split_a', 'split_b', 'path_a', 'path_b', 'sha256'])
        for row in exact_content_details:
            writer.writerow(row)

    print(
        "提示：同名文件只作为警告；只有图像内容完全一致才默认判为直接泄露。"
        "即使SHA256检查全部通过，同一大图相邻patch/同一地理场景跨集合仍需场景ID或空间分块规则检查。"
    )
    print(f"审计报告已保存: {audit_path}")
    print(f"完全重复图像明细已保存: {csv_path}")
    print("=" * 70)

    if fatal_issues and config.strict_leakage_check:
        exact_count = sum(x[2] for x in fatal_issues if x[1] == 'exact_content')
        same_stem_count = sum(x[2] for x in fatal_issues if x[1] == 'same_stem')
        parts = []
        if exact_count:
            parts.append(f"完全相同图像内容 {exact_count} 组")
        if same_stem_count:
            parts.append(f"同stem {same_stem_count} 个（block_on_same_stem=True）")
        detail = '；'.join(parts) if parts else '发现阻断项'
        raise RuntimeError(
            f"数据泄露审计发现需要阻断训练的问题：{detail}。"
            f"请查看 {csv_path} 和 {audit_path}，先修正数据划分。"
        )

def load_data_with_validation(data_root):
    train_img_dir = os.path.join(data_root, 'images', 'train')
    train_anno_dir = os.path.join(data_root, 'annotations', 'train')
    val_img_dir = os.path.join(data_root, 'images', 'validation')
    val_anno_dir = os.path.join(data_root, 'annotations', 'validation')
    test_img_dir = os.path.join(data_root, 'images', 'test')
    test_anno_dir = os.path.join(data_root, 'annotations', 'test')

    required_dirs = [
        train_img_dir, train_anno_dir,
        val_img_dir, val_anno_dir,
        test_img_dir, test_anno_dir,
    ]
    for directory in required_dirs:
        if not os.path.exists(directory):
            raise FileNotFoundError(f"目录不存在：{directory}")

    print("加载训练集...")
    train_imgs, train_annos, train_labels = collect_pairs(train_img_dir, train_anno_dir)
    print("加载验证集...")
    val_imgs, val_annos, val_labels = collect_pairs(val_img_dir, val_anno_dir)
    print("加载测试集索引（开发模式不会进行Test推理）...")
    test_imgs, test_annos, test_labels = collect_pairs(test_img_dir, test_anno_dir)

    print("\n数据集统计:")
    print(f"训练集: {len(train_imgs)} | 滑坡 {np.sum(train_labels == 1)} | 正常 {np.sum(train_labels == 0)}")
    print(f"验证集: {len(val_imgs)} | 滑坡 {np.sum(val_labels == 1)} | 正常 {np.sum(val_labels == 0)}")
    print(f"测试集: {len(test_imgs)} | 滑坡 {np.sum(test_labels == 1)} | 正常 {np.sum(test_labels == 0)}")

    audit_split_leakage(train_imgs, val_imgs, test_imgs)

    return (
        (train_imgs, train_annos, train_labels),
        (val_imgs, val_annos, val_labels),
        (test_imgs, test_annos, test_labels),
    )


# =============================================================================
# 6. Shared RAM store + Dataset
# =============================================================================
class SharedH5Store:
    """
    One store per split. Multiple Dataset views can share the SAME loaded arrays.

    This fixes the original RAM duplication where normal Train samples were loaded
    independently by AE dataset, SVDD dataset, and center-init dataset.
    """
    def __init__(self, img_paths, anno_paths, preload_to_ram=True, name='Dataset'):
        assert len(img_paths) == len(anno_paths)
        self.img_paths = list(img_paths)
        self.anno_paths = list(anno_paths)
        self.preload_to_ram = preload_to_ram
        self.name = name
        self.images_ram = None
        self.masks_ram = None

        if self.preload_to_ram:
            print(f"正在将 {name} 的 {len(self.img_paths)} 个样本预加载到共享内存缓存...")
            self.images_ram = []
            self.masks_ram = []
            for idx in tqdm(range(len(self.img_paths)), desc=f"Loading {name}"):
                image = prepare_image_shape(read_h5_image(self.img_paths[idx]))
                mask = binarize_mask(read_h5_mask_raw(self.anno_paths[idx]))
                self.images_ram.append(image)
                self.masks_ram.append(mask)
            print(f"{name} 共享缓存完成。")

    def get(self, idx):
        if self.preload_to_ram:
            # Copy in Dataset before augmentation/normalization so shared cache is never mutated.
            return self.images_ram[idx], self.masks_ram[idx]

        image = prepare_image_shape(read_h5_image(self.img_paths[idx]))
        mask = binarize_mask(read_h5_mask_raw(self.anno_paths[idx]))
        return image, mask


class LandslideImageDataset(Dataset):
    def __init__(
        self,
        img_paths,
        anno_paths,
        labels,
        use_augmentation=False,
        is_training=True,
        only_normal=False,
        preload_to_ram=True,
        shared_store=None,
    ):
        assert len(img_paths) == len(anno_paths) == len(labels)
        self.img_paths = list(img_paths)
        self.anno_paths = list(anno_paths)
        self.labels_all = np.asarray(labels, dtype=np.int64)
        self.use_augmentation = use_augmentation
        self.is_training = is_training

        if shared_store is None:
            self.store = SharedH5Store(
                img_paths,
                anno_paths,
                preload_to_ram=preload_to_ram,
                name='Standalone',
            )
        else:
            self.store = shared_store

        if only_normal:
            self.indices = np.where(self.labels_all == 0)[0].tolist()
        else:
            self.indices = list(range(len(self.labels_all)))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        base_idx = self.indices[idx]
        try:
            image, mask = self.store.get(base_idx)
            image = np.asarray(image, dtype=np.float32).copy()
            mask = np.asarray(mask, dtype=np.float32).copy()
        except Exception:
            return None, None, None

        image, mask = resize_image_mask_if_needed(image, mask)
        image = normalize_image_per_band(image)

        if self.use_augmentation and self.is_training:
            if np.random.random() > 0.5:
                image = np.flip(image, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.random() > 0.5:
                image = np.flip(image, axis=1).copy()
                mask = np.flip(mask, axis=0).copy()
            if np.random.random() > 0.4:
                k = np.random.randint(1, 4)
                image = np.rot90(image, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()
            if np.random.random() > 0.5:
                alpha = np.random.uniform(
                    0.85, 1.15, size=(config.in_channels, 1, 1)
                ).astype(np.float32)
                image = np.clip(image * alpha, 0, 1)
            noise = np.random.normal(0, 0.008, image.shape).astype(np.float32)
            image = np.clip(image + noise, 0, 1)

        label = torch.tensor(self.labels_all[base_idx], dtype=torch.long)
        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
            label,
        )


def custom_collate(batch):
    batch = [(img, mask, label) for img, mask, label in batch if img is not None]
    if not batch:
        raise ValueError("批次中无有效样本")
    imgs, masks, labels = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), torch.stack(labels)


# =============================================================================
# 7. Model
# =============================================================================
class ResConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super().__init__()
        if stride == 2:
            kernel1, pad1 = 4, 1
        else:
            kernel1, pad1 = 3, 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel1, stride, pad1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = out + self.shortcut(x)
        return self.relu(out)


class SpectralTransformerBlock(nn.Module):
    """
    IMPORTANT naming clarification:
    This block operates on LEARNED feature channels after CNN encoding (e.g. 512
    channels), not directly on the 14 raw spectral bands. In the paper it is safer
    to describe it as feature-channel self-attention / spectral-informed channel
    attention rather than raw-band Transformer attention.
    """
    def __init__(self, channels, head=2, d_model=64):
        super().__init__()
        self.channels = channels
        self.d_model = d_model
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc_in = nn.Linear(1, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=head,
            batch_first=True,
        )
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.gap(x).view(b, c, 1)
        y = self.fc_in(y)
        y_norm = self.norm(y)
        attn_out, _ = self.mha(y_norm, y_norm, y_norm, need_weights=False)
        weight = self.fc_out(attn_out)
        weight = torch.sigmoid(weight.squeeze(-1)).view(b, c, 1, 1)
        return x * weight


class TerrainPriorExtractor(nn.Module):
    """
    Terrain branch.

    Input:
        configured terrain channels (default: last two channels)
    Output:
        terrain_prior:     [B, 1, H, W]
        terrain_embedding: [B, 32]
    """
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.prior_head = nn.Sequential(
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        terrain_indices = normalize_channel_indices(
            config.terrain_channel_indices,
            x.shape[1],
        )
        if len(terrain_indices) != 2:
            raise ValueError("TerrainPriorExtractor 当前设计要求恰好2个地形通道")

        terrain = x[:, list(terrain_indices), :, :]
        feat = self.encoder(terrain)
        prior = self.prior_head(feat)
        embedding = self.pool(feat).flatten(1)
        return prior, embedding


class Encoder(nn.Module):
    """Terrain-guided multi-scale latent encoder."""
    def __init__(self):
        super().__init__()
        dim_h = config.dim_h

        self.block1 = ResConvBlock(config.in_channels, dim_h, stride=2)       # 64x64
        self.block2 = ResConvBlock(dim_h, dim_h * 2, stride=2)               # 32x32
        self.block3 = ResConvBlock(dim_h * 2, dim_h * 4, stride=2)           # 16x16
        self.block4 = ResConvBlock(dim_h * 4, dim_h * 6, stride=1)           # 16x16
        self.block5 = ResConvBlock(dim_h * 6, dim_h * 8, stride=2)           # 8x8

        self.spectral_attention = SpectralTransformerBlock(
            channels=dim_h * 8,
            head=2,
            d_model=64,
        )
        self.terrain_extractor = TerrainPriorExtractor()
        self.gap = nn.AdaptiveAvgPool2d(1)

        # 128 + 256 + 384 + 512 = 1280; terrain embedding = 32; total = 1312.
        self.dropout = nn.Dropout(p=config.dropout_rate)
        self.fc = nn.Linear(dim_h * 20 + 32, config.latent_dim, bias=False)

    def forward(self, x):
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)
        f4 = self.block4(f3)
        f5 = self.block5(f4)

        f5 = self.spectral_attention(f5)
        terrain_prior, terrain_embedding = self.terrain_extractor(x)

        feat2 = self.gap(f2).flatten(1)
        feat3 = self.gap(f3).flatten(1)
        feat4 = self.gap(f4).flatten(1)
        feat5 = self.gap(f5).flatten(1)

        fusion = torch.cat(
            [feat2, feat3, feat4, feat5, terrain_embedding],
            dim=1,
        )
        fusion = self.dropout(fusion)
        z = self.fc(fusion)

        return z, [f1, f2, f3, f4], terrain_prior, terrain_embedding


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        dim_h = config.dim_h
        fc_out = dim_h * 8 * 8 * 8

        self.fc = nn.Sequential(
            nn.Linear(config.latent_dim, fc_out, bias=False),
            nn.ReLU(inplace=True),
        )
        self.deconv5 = nn.Sequential(
            nn.ConvTranspose2d(dim_h * 8, dim_h * 6, 4, 2, 1, bias=False),
            nn.BatchNorm2d(dim_h * 6),
            nn.ReLU(True),
        )
        self.deconv4 = nn.Sequential(
            nn.Conv2d(dim_h * 6, dim_h * 4, 3, 1, 1, bias=False),
            nn.BatchNorm2d(dim_h * 4),
            nn.ReLU(True),
        )
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(dim_h * 4, dim_h * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(dim_h * 2),
            nn.ReLU(True),
        )
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(dim_h * 2, dim_h, 4, 2, 1, bias=False),
            nn.BatchNorm2d(dim_h),
            nn.ReLU(True),
        )
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(dim_h, config.in_channels, 4, 2, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, z, enc_features):
        x = self.fc(z).view(-1, config.dim_h * 8, 8, 8)
        x = self.deconv5(x) + enc_features[3]
        x = self.deconv4(x) + enc_features[2]
        x = self.deconv3(x) + enc_features[1]
        x = self.deconv2(x) + enc_features[0]
        return self.deconv1(x)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        # FIX: removed the duplicate, separately-parameterized TerrainPriorExtractor.
        # The ONLY terrain branch is self.encoder.terrain_extractor.

    def forward(self, x):
        z, enc_features, terrain_prior, _ = self.encoder(x)
        x_recon = self.decoder(z, enc_features)
        return x_recon, z, terrain_prior


class DeepSVDD(nn.Module):
    """
    Terrain-guided Deep-SVDD-style model.

    anomaly score = ||z - c||^2

    Scientific wording:
        Because training uses anomaly labels to push anomalies away from the center,
        this is not a classical fully-unsupervised one-class Deep SVDD.
    """
    def __init__(self, encoder, center=None):
        super().__init__()
        self.encoder = encoder
        if center is None:
            center = torch.zeros(config.latent_dim)
        self.register_buffer('center', center.clone().detach())

    def forward(self, x):
        z, features, terrain_prior, terrain_embedding = self.encoder(x)
        dist = torch.sum((z - self.center) ** 2, dim=1)
        return dist, z, terrain_prior, terrain_embedding

    def init_center(self, data_loader, device):
        self.eval()
        zs = []
        with torch.no_grad():
            for imgs, _, _ in data_loader:
                imgs = imgs.to(device, non_blocking=True)
                z, _, _, _ = self.encoder(imgs)
                zs.append(z.cpu())

        if not zs:
            raise RuntimeError("中心初始化失败：没有正常训练样本")

        z_all = torch.cat(zs, dim=0)
        center = torch.mean(z_all, dim=0).to(device)

        # FIX: preserve sign when moving near-zero center components away from zero.
        eps = config.center_epsilon
        small = torch.abs(center) < eps
        signs = torch.sign(center)
        signs[signs == 0] = 1.0
        center[small] = signs[small] * eps

        self.center.copy_(center)
        return self.center


# =============================================================================
# 8. Losses
# =============================================================================
def gradient_difference_loss(pred, target):
    gx_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gx_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    gy_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gy_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    return torch.mean(torch.abs(gx_p - gx_t)) + torch.mean(torch.abs(gy_p - gy_t))


def weighted_recon_loss(
    recon,
    original,
    mask,
    slope_weight,
    terrain_prior=None,
    terrain_weight_factor=0.0,
):
    """
    Mask-weighted reconstruction loss.

    FIX:
        terrain_weight_factor=0.0 genuinely means NO terrain-prior weighting.
        This is different from passing an all-ones terrain map, which would add a
        constant extra weight to every pixel and alter the relative loss scale.
    """
    mask_exp = mask.unsqueeze(1).expand(-1, recon.shape[1], -1, -1)
    weights = mask_exp * (slope_weight - 1.0) + 1.0

    if terrain_prior is not None and terrain_weight_factor != 0.0:
        terrain_exp = terrain_prior.expand(-1, recon.shape[1], -1, -1)
        weights = weights + terrain_exp * terrain_weight_factor

    return torch.mean(weights * (recon - original) ** 2)


def terrain_supervision_loss(terrain_prior, mask):
    target = mask.unsqueeze(1).float()
    return nn.BCELoss()(terrain_prior, target)


def svdd_soft_boundary_loss(dist, labels, margin, lambda_anomaly):
    normal_mask = labels == 0
    anomaly_mask = labels == 1

    zero = dist.sum() * 0.0
    loss_normal = torch.mean(dist[normal_mask]) if normal_mask.any() else zero
    loss_anomaly = (
        torch.mean(torch.clamp(margin - dist[anomaly_mask], min=0.0))
        if anomaly_mask.any()
        else zero
    )
    total = loss_normal + lambda_anomaly * loss_anomaly
    return total, float(loss_normal.detach().item()), float(loss_anomaly.detach().item())


# =============================================================================
# 9. Training
# =============================================================================
def load_state_dict_compat(path, map_location):
    """PyTorch-version-compatible checkpoint loading."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def train_autoencoder(model, train_loader, val_loader):
    print("\n" + "=" * 60)
    print("开始自编码器预训练（仅正常Train；Validation也仅统计正常样本）...")

    model = model.to(config.device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.lr_ae,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=8,
        T_mult=2,
        eta_min=1e-6,
    )

    train_loss_history = []
    val_loss_history = []
    best_val_loss = float('inf')
    best_ae_path = os.path.join(config.save_dir, 'best_autoencoder_full.pth')
    patience_counter = 0

    for epoch in range(config.epochs_ae):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for imgs, masks, _ in tqdm(
            train_loader,
            desc=f"AE Epoch {epoch + 1}/{config.epochs_ae}",
        ):
            imgs = imgs.to(config.device, non_blocking=True)
            masks = masks.to(config.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            x_recon, _, terrain_prior = model(imgs)

            loss_mse = weighted_recon_loss(
                x_recon,
                imgs,
                masks,
                slope_weight=config.slope_weight,
                terrain_prior=terrain_prior,
                terrain_weight_factor=config.terrain_recon_weight_factor,
            )
            loss_gdl = gradient_difference_loss(x_recon, imgs)
            loss_terrain = terrain_supervision_loss(terrain_prior, masks)

            loss = (
                loss_mse
                + config.gdl_weight * loss_gdl
                + config.terrain_loss_weight * loss_terrain
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = imgs.size(0)
            train_loss_sum += loss.item() * batch_n
            train_count += batch_n

        avg_train_loss = train_loss_sum / max(train_count, 1)
        train_loss_history.append(avg_train_loss)

        model.eval()
        val_loss_sum = 0.0
        normal_count = 0

        with torch.no_grad():
            for imgs, masks, labels in val_loader:
                labels = labels.to(config.device, non_blocking=True)
                normal_mask = labels == 0
                if not normal_mask.any():
                    continue

                imgs = imgs.to(config.device, non_blocking=True)[normal_mask]
                masks = masks.to(config.device, non_blocking=True)[normal_mask]

                x_recon, _, terrain_prior = model(imgs)
                loss_mse = weighted_recon_loss(
                    x_recon,
                    imgs,
                    masks,
                    slope_weight=config.slope_weight,
                    terrain_prior=terrain_prior,
                    terrain_weight_factor=config.terrain_recon_weight_factor,
                )
                loss_gdl = gradient_difference_loss(x_recon, imgs)
                loss_terrain = terrain_supervision_loss(terrain_prior, masks)
                loss = (
                    loss_mse
                    + config.gdl_weight * loss_gdl
                    + config.terrain_loss_weight * loss_terrain
                )

                batch_n = imgs.size(0)
                val_loss_sum += loss.item() * batch_n
                normal_count += batch_n

        avg_val_loss = val_loss_sum / normal_count if normal_count > 0 else float('inf')
        val_loss_history.append(avg_val_loss)
        scheduler.step()

        print(
            f"AE Epoch {epoch + 1:3d} | "
            f"Train Loss: {avg_train_loss:.6f} | "
            f"Val Normal Loss: {avg_val_loss:.6f}"
        )

        if avg_val_loss < best_val_loss - 1e-6:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_ae_path)
            patience_counter = 0
            print("✓ AE验证损失下降，保存最佳权重")
        else:
            patience_counter += 1
            if patience_counter >= config.patience_ae:
                print(f"AE早停触发，共训练 {epoch + 1} 轮")
                break

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.load_state_dict(load_state_dict_compat(best_ae_path, config.device))
    print(f"\n自编码器预训练完成，最佳验证正常损失: {best_val_loss:.6f}")
    return model, train_loss_history, val_loss_history


def train_deep_svdd(model, train_loader, val_loader):
    print("\n" + "=" * 60)
    print("开始 Deep-SVDD-style 训练（正常拉向中心 + 异常推离中心）...")

    model = model.to(config.device)
    optimizer = optim.AdamW(
        model.encoder.parameters(),
        lr=config.lr_svdd,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6,
    )

    train_loss_history = []
    val_loss_history = []
    val_auc_history = []
    val_recall_history = []

    best_val_auc = -np.inf
    best_model_path = os.path.join(config.save_dir, 'best_deep_svdd.pth')
    patience_counter = 0

    for epoch in range(config.epochs_svdd):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for imgs, _, labels in tqdm(
            train_loader,
            desc=f"SVDD Epoch {epoch + 1}/{config.epochs_svdd}",
        ):
            imgs = imgs.to(config.device, non_blocking=True)
            labels = labels.to(config.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            dist, _, _, _ = model(imgs)
            loss, _, _ = svdd_soft_boundary_loss(
                dist,
                labels,
                config.svdd_margin,
                config.svdd_lambda,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), max_norm=1.0)
            optimizer.step()

            batch_n = imgs.size(0)
            train_loss_sum += loss.item() * batch_n
            train_count += batch_n

        avg_train_loss = train_loss_sum / max(train_count, 1)
        train_loss_history.append(avg_train_loss)

        # FIX: validation loss now uses THE SAME loss definition as Train,
        # so Train/Val SVDD loss curves are scientifically comparable.
        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        all_scores = []
        all_labels = []

        with torch.no_grad():
            for imgs, _, labels in val_loader:
                imgs = imgs.to(config.device, non_blocking=True)
                labels = labels.to(config.device, non_blocking=True)
                dist, _, _, _ = model(imgs)

                val_batch_loss, _, _ = svdd_soft_boundary_loss(
                    dist,
                    labels,
                    config.svdd_margin,
                    config.svdd_lambda,
                )
                batch_n = imgs.size(0)
                val_loss_sum += val_batch_loss.item() * batch_n
                val_count += batch_n

                all_scores.extend(dist.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        avg_val_loss = val_loss_sum / max(val_count, 1)
        val_loss_history.append(avg_val_loss)

        if len(np.unique(all_labels)) < 2:
            raise RuntimeError("Validation 必须同时包含 Normal 和 Landslide 才能计算 AUC")

        val_auc = roc_auc_score(all_labels, all_scores)
        val_auc_history.append(val_auc)

        fpr_tmp, tpr_tmp, _ = roc_curve(all_labels, all_scores)
        best_idx_tmp = int(np.argmax(tpr_tmp - fpr_tmp))
        val_recall_history.append(float(tpr_tmp[best_idx_tmp]))
        scheduler.step()

        print(
            f"SVDD Epoch {epoch + 1:3d} | "
            f"Train Loss: {avg_train_loss:.6f} | "
            f"Val Loss: {avg_val_loss:.6f} | "
            f"Val AUC: {val_auc:.4f}"
        )

        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
            print("✓ Validation AUC提升，保存最佳SVDD模型")
        else:
            patience_counter += 1
            if patience_counter >= config.patience_svdd:
                print(
                    f"SVDD早停触发，共训练 {epoch + 1} 轮，"
                    f"最佳Validation AUC: {best_val_auc:.4f}"
                )
                break

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.load_state_dict(load_state_dict_compat(best_model_path, config.device))
    print(f"\nDeep SVDD训练完成，最佳Validation AUC: {best_val_auc:.4f}")
    return (
        model,
        train_loss_history,
        val_loss_history,
        val_auc_history,
        val_recall_history,
    )


# =============================================================================
# 10. Evaluation
# =============================================================================
def _collect_scores(model, data_loader, desc, return_features=False):
    model.eval()
    all_scores = []
    all_labels = []
    all_features = []

    with torch.no_grad():
        for imgs, _, labels in tqdm(data_loader, desc=desc):
            imgs = imgs.to(config.device, non_blocking=True)
            dist, z, _, _ = model(imgs)
            all_scores.extend(dist.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            if return_features:
                all_features.append(z.cpu().numpy())

    all_scores = np.asarray(all_scores, dtype=np.float64)
    all_labels = np.asarray(all_labels, dtype=np.int64)
    features = None
    if return_features and all_features:
        features = np.concatenate(all_features, axis=0)
    return all_scores, all_labels, features


def _metrics_from_scores(all_scores, all_labels, threshold):
    if len(np.unique(all_labels)) < 2:
        raise RuntimeError("评估集必须同时包含 Normal 和 Landslide 才能计算ROC-AUC")

    auc = roc_auc_score(all_labels, all_scores)
    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
    y_pred = (all_scores >= threshold).astype(np.int64)

    cm = confusion_matrix(all_labels, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    recall_anomaly = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    recall_normal = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = accuracy_score(all_labels, y_pred)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        2 * precision * recall_anomaly / (precision + recall_anomaly)
        if (precision + recall_anomaly) > 0
        else 0.0
    )
    auprc = average_precision_score(all_labels, all_scores)

    return {
        'auc': float(auc),
        'best_threshold': float(threshold),
        'recall_anomaly': float(recall_anomaly),
        'recall_normal': float(recall_normal),
        'precision': float(precision),
        'f1': float(f1),
        'accuracy': float(accuracy),
        'auprc': float(auprc),
        'confusion_matrix': cm,
        'all_scores': all_scores,
        'all_labels': all_labels,
        # FIX: every dataset stores its OWN ROC coordinates.
        'fpr': fpr,
        'tpr': tpr,
        'roc_thresholds': thresholds,
    }


def search_threshold_on_val(model, data_loader, target_recall=0.85, return_features=False):
    print("\n在 Validation 上搜索工作阈值...")
    all_scores, all_labels, features = _collect_scores(
        model,
        data_loader,
        desc='Validation评估',
        return_features=return_features,
    )

    auc = roc_auc_score(all_labels, all_scores)
    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)

    valid_idx = np.where(tpr >= target_recall)[0]
    if len(valid_idx) == 0:
        best_idx = int(np.argmax(tpr - fpr))
        print(f"警告：无法达到目标Recall≥{target_recall:.2f}，改用Youden Index阈值")
    else:
        best_idx_in_valid = int(np.argmin(fpr[valid_idx]))
        best_idx = int(valid_idx[best_idx_in_valid])

    best_threshold = float(thresholds[best_idx])
    results = _metrics_from_scores(all_scores, all_labels, best_threshold)
    if features is not None:
        results['all_features'] = features

    print(f"Validation AUC: {auc:.4f}")
    print(f"固定阈值: {best_threshold:.6f}")
    print(f"滑坡Recall: {results['recall_anomaly']:.4f}")
    print(f"正常Recall: {results['recall_normal']:.4f}")
    print(f"Accuracy: {results['accuracy']:.4f} | F1: {results['f1']:.4f}")
    return results


def evaluate_with_fixed_threshold(
    model,
    data_loader,
    threshold,
    dataset_name='Test Set',
    return_features=False,
):
    print(f"\n在 {dataset_name} 上进行固定阈值评估...")
    all_scores, all_labels, features = _collect_scores(
        model,
        data_loader,
        desc=f'评估{dataset_name}',
        return_features=return_features,
    )

    results = _metrics_from_scores(all_scores, all_labels, threshold)
    if features is not None:
        results['all_features'] = features

    print(f"{dataset_name} AUC: {results['auc']:.4f}")
    print(f"使用Validation固定阈值: {threshold:.6f}")
    print(
        f"滑坡Recall: {results['recall_anomaly']:.4f} | "
        f"正常Recall: {results['recall_normal']:.4f} | "
        f"Acc: {results['accuracy']:.4f} | F1: {results['f1']:.4f}"
    )
    return results


# =============================================================================
# 11. Visualization helpers
# =============================================================================
def safe_tsne(features, random_state=42):
    features = np.asarray(features)
    n_samples = features.shape[0]
    if n_samples < 3:
        return None
    perplexity = min(30, max(2, n_samples - 1))
    if perplexity >= n_samples:
        perplexity = n_samples - 1
    return TSNE(
        n_components=2,
        random_state=random_state,
        perplexity=perplexity,
        init='pca',
        learning_rate='auto',
    ).fit_transform(features)


def get_preview_rgb(tensor_chw):
    """
    Return a visual 3-channel preview WITHOUT falsely assuming DEM/Slope are RGB.
    If config.rgb_indices is None, channels 0/1/2 are displayed as Pseudo-RGB.
    """
    c = tensor_chw.shape[0]
    terrain_idx = set(normalize_channel_indices(config.terrain_channel_indices, c))

    if config.rgb_indices is None:
        candidates = [i for i in range(c) if i not in terrain_idx]
        if len(candidates) < 3:
            raise RuntimeError("没有足够的非地形通道用于三通道预览")
        idx = tuple(candidates[:3])
        label = f"Pseudo-RGB (channels {idx[0]},{idx[1]},{idx[2]})"
    else:
        idx = normalize_channel_indices(config.rgb_indices, c)
        if len(idx) != 3:
            raise ValueError("rgb_indices 必须恰好包含3个通道索引")
        if terrain_idx.intersection(idx):
            raise ValueError(
                f"rgb_indices={idx} 与 terrain_channel_indices={tuple(terrain_idx)} 重叠；"
                "请核对真实通道顺序，避免把DEM/Slope当RGB。"
            )
        label = f"RGB preview (channels {idx[0]},{idx[1]},{idx[2]})"

    arr = tensor_chw[list(idx)].detach().cpu().numpy().transpose(1, 2, 0)
    arr_min = arr.min(axis=(0, 1), keepdims=True)
    arr_max = arr.max(axis=(0, 1), keepdims=True)
    arr = (arr - arr_min) / (arr_max - arr_min + 1e-8)
    return arr, label


def plot_roc(results_list, names, save_path):
    plt.figure(figsize=(8, 6))
    for res, name in zip(results_list, names):
        plt.plot(res['fpr'], res['tpr'], label=f"{name} AUC={res['auc']:.4f}")
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_pr(results_list, names, save_path):
    plt.figure(figsize=(8, 6))
    for res, name in zip(results_list, names):
        precision, recall, _ = precision_recall_curve(
            res['all_labels'],
            res['all_scores'],
        )
        plt.plot(recall, precision, label=f"{name} AUPRC={res['auprc']:.4f}")
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def visualize_all(
    model,
    ae_snapshot,
    val_loader,
    val_results,
    ae_train_loss,
    ae_val_loss,
    svdd_train_loss,
    svdd_val_loss,
    svdd_val_auc,
    test_loader=None,
    test_results=None,
):
    save_dir = config.save_dir
    print("\n" + "=" * 60)
    print("开始生成科研可视化图表...")

    # 1. Autoencoder Loss
    plt.figure(figsize=(8, 5))
    plt.plot(ae_train_loss, label='Train Normal')
    plt.plot(ae_val_loss, label='Validation Normal')
    plt.title('Autoencoder Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'ae_loss_curve.png'))
    plt.close()

    # 2. SVDD Loss (now same definition on Train/Val)
    plt.figure(figsize=(8, 5))
    plt.plot(svdd_train_loss, label='Train')
    plt.plot(svdd_val_loss, label='Validation')
    plt.title('Deep-SVDD-style Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Same Objective Loss')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'svdd_loss_curve.png'))
    plt.close()

    # 3. Validation AUC history
    plt.figure(figsize=(8, 5))
    plt.plot(svdd_val_auc, marker='o')
    plt.title('Validation AUC During SVDD Training')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'svdd_val_auc_curve.png'))
    plt.close()

    eval_results = [val_results]
    eval_names = ['Validation']
    if test_results is not None:
        eval_results.append(test_results)
        eval_names.append('Test')

    # 4. Correct ROC: each dataset uses its own fpr/tpr.
    plot_roc(
        eval_results,
        eval_names,
        os.path.join(save_dir, 'roc_curves.png'),
    )

    # 5. PR curves
    plot_pr(
        eval_results,
        eval_names,
        os.path.join(save_dir, 'pr_curves.png'),
    )

    # 6. Threshold tradeoff on Validation only
    plt.figure(figsize=(8, 5))
    th = val_results['roc_thresholds']
    finite = np.isfinite(th)
    plt.plot(th[finite], val_results['fpr'][finite], label='FPR')
    plt.plot(th[finite], val_results['tpr'][finite], label='TPR')
    plt.axvline(
        val_results['best_threshold'],
        linestyle='--',
        label=f"Threshold={val_results['best_threshold']:.3f}",
    )
    plt.xlabel('Anomaly-score Threshold')
    plt.ylabel('Rate')
    plt.title('Threshold Tradeoff - Validation')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'threshold_tradeoff_validation.png'))
    plt.close()

    # 7+. Score distributions, boxplots, confusion matrices, latent t-SNE
    for res, name in zip(eval_results, eval_names):
        suffix = name.lower()
        scores = res['all_scores']
        labels = res['all_labels']

        plt.figure(figsize=(8, 5))
        plt.hist(scores[labels == 0], bins=30, alpha=0.7, label='Normal')
        plt.hist(scores[labels == 1], bins=30, alpha=0.7, label='Landslide')
        plt.axvline(res['best_threshold'], linestyle='--', label='Fixed threshold')
        plt.xlabel('Squared Distance to Normal Center')
        plt.ylabel('Count')
        plt.title(f'Anomaly Score Distribution - {name}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'score_distribution_{suffix}.png'))
        plt.close()

        plt.figure(figsize=(7, 5))
        plt.boxplot(
            [scores[labels == 0], scores[labels == 1]],
            tick_labels=['Normal', 'Landslide'],
        )
        plt.axhline(res['best_threshold'], linestyle='--', label='Fixed threshold')
        plt.ylabel('Squared Distance to Normal Center')
        plt.title(f'Anomaly Score Boxplot - {name}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'score_boxplot_{suffix}.png'))
        plt.close()

        cm = res['confusion_matrix']
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=['Normal', 'Landslide'],
        )
        fig, ax = plt.subplots(figsize=(6, 5))
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(f'Confusion Matrix - {name}')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'confusion_matrix_{suffix}.png'))
        plt.close()

        row_sum = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
        disp_norm = ConfusionMatrixDisplay(
            confusion_matrix=cm_norm,
            display_labels=['Normal', 'Landslide'],
        )
        fig, ax = plt.subplots(figsize=(6, 5))
        disp_norm.plot(ax=ax, colorbar=False, values_format='.2f')
        ax.set_title(f'Normalized Confusion Matrix - {name}')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'normalized_confusion_matrix_{suffix}.png'))
        plt.close()

        if 'all_features' in res and res['all_features'] is not None:
            features = res['all_features']
            labels_tsne = labels.copy()
            if features.shape[0] > 1000:
                rng = np.random.default_rng(42)
                idx = rng.choice(features.shape[0], 1000, replace=False)
                features = features[idx]
                labels_tsne = labels_tsne[idx]

            proj = safe_tsne(features)
            if proj is not None:
                # FIX: no fake "hypersphere boundary" circle is drawn in t-SNE space.
                plt.figure(figsize=(8, 6))
                plt.scatter(
                    proj[labels_tsne == 0, 0],
                    proj[labels_tsne == 0, 1],
                    label='Normal',
                    alpha=0.6,
                )
                plt.scatter(
                    proj[labels_tsne == 1, 0],
                    proj[labels_tsne == 1, 1],
                    label='Landslide',
                    alpha=0.6,
                )
                plt.title(f't-SNE of 512-D Latent Representations - {name}')
                plt.xlabel('t-SNE 1')
                plt.ylabel('t-SNE 2')
                plt.legend()
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f'latent_tsne_{suffix}.png'))
                plt.close()

    # Reconstruction uses an INDEPENDENT AE snapshot that was not modified by SVDD.
    vis_loader = test_loader if test_loader is not None else val_loader
    vis_name = 'Test' if test_loader is not None else 'Validation'
    ae_snapshot = ae_snapshot.to(config.device)
    ae_snapshot.eval()

    with torch.no_grad():
        batch = next(iter(vis_loader))
        imgs = batch[0].to(config.device)
        recon, _, _ = ae_snapshot(imgs)

        idx = 0
        orig_preview, preview_label = get_preview_rgb(imgs[idx])
        recon_preview, _ = get_preview_rgb(recon[idx])
        err = np.abs(orig_preview - recon_preview).mean(axis=2)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(orig_preview)
        axes[0].set_title(f'Original {preview_label}')
        axes[0].axis('off')
        axes[1].imshow(recon_preview)
        axes[1].set_title(f'Reconstructed {preview_label}')
        axes[1].axis('off')
        im = axes[2].imshow(err, cmap='inferno')
        axes[2].set_title('Preview Reconstruction Error')
        axes[2].axis('off')
        plt.colorbar(im, ax=axes[2])
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'reconstruction_{vis_name.lower()}.png'))
        plt.close()

        # Encoder feature maps from the AE snapshot, not SVDD-modified encoder.
        _, enc_features, _, _ = ae_snapshot.encoder(imgs[:1])
        feat_maps = enc_features[3][0, :8].cpu().numpy()
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        for i, ax in enumerate(axes.flat):
            ax.imshow(feat_maps[i], cmap='viridis')
            ax.axis('off')
            ax.set_title(f'Ch {i + 1}')
        plt.suptitle(f'AE Encoder Feature Maps (Layer 4) - {vis_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'ae_encoder_feature_maps_{vis_name.lower()}.png'))
        plt.close()

    ae_snapshot = ae_snapshot.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Metrics summary
    rows = []
    for res, name in zip(eval_results, eval_names):
        rows.append({
            'Dataset': name,
            'AUC': res['auc'],
            'AUPRC': res['auprc'],
            'Landslide Recall': res['recall_anomaly'],
            'Normal Recall': res['recall_normal'],
            'Accuracy': res['accuracy'],
            'Precision': res['precision'],
            'F1-Score': res['f1'],
            'Threshold': res['best_threshold'],
        })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, 'metrics_summary.csv'), index=False, encoding='utf-8-sig')

    fig, ax = plt.subplots(figsize=(11, max(2.5, 1.2 + 0.8 * len(df))))
    ax.axis('off')
    table = ax.table(
        cellText=df.round(4).values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)
    plt.title('Metrics Summary')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_summary.png'))
    plt.close()

    print("✓ 可视化已生成完毕，保存至:", save_dir)


def export_ablation_results(val_results, test_results=None):
    csv_path = os.path.join(config.save_dir, 'ablation_metrics.csv')
    rows = [('Validation', val_results)]
    if test_results is not None:
        rows.append(('Test', test_results))

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Experiment', 'Dataset', 'AUC', 'Landslide Recall', 'Normal Recall',
            'Accuracy', 'Precision', 'F1-Score', 'AUPRC', 'Threshold',
            'TN', 'FP', 'FN', 'TP',
        ])
        for name, res in rows:
            tn, fp, fn, tp = res['confusion_matrix'].ravel()
            writer.writerow([
                'Terrain_FeatureChannelAttention_DeepSVDD',
                name,
                f"{res['auc']:.4f}",
                f"{res['recall_anomaly']:.4f}",
                f"{res['recall_normal']:.4f}",
                f"{res['accuracy']:.4f}",
                f"{res['precision']:.4f}",
                f"{res['f1']:.4f}",
                f"{res['auprc']:.4f}",
                f"{res['best_threshold']:.6f}",
                tn, fp, fn, tp,
            ])
    print(f"实验指标已导出至: {csv_path}")


def collect_embeddings_for_visualization(model, loader, max_samples=1000):
    model.eval()
    zs = []
    terrains = []
    labels_all = []
    count = 0

    with torch.no_grad():
        for imgs, _, labels in loader:
            imgs = imgs.to(config.device, non_blocking=True)
            _, z, _, terrain_embedding = model(imgs)
            zs.append(z.cpu().numpy())
            terrains.append(terrain_embedding.cpu().numpy())
            labels_all.append(labels.numpy())
            count += len(labels)
            if count >= max_samples:
                break

    z = np.concatenate(zs, axis=0)[:max_samples]
    terrain = np.concatenate(terrains, axis=0)[:max_samples]
    labels = np.concatenate(labels_all, axis=0)[:max_samples]
    return z, terrain, labels


def visualize_terrain_spectral(model, loader, dataset_name='Validation'):
    """Interpretability visualization using the ACTUAL trained terrain branch."""
    save = config.save_dir
    model.eval()

    imgs, _, _ = next(iter(loader))
    imgs_gpu = imgs.to(config.device)

    with torch.no_grad():
        _, _, terrain_prior, _ = model(imgs_gpu)

    # Learned terrain prior from the trained encoder terrain branch.
    terrain_map = terrain_prior[0, 0].cpu().numpy()
    plt.figure(figsize=(6, 5))
    plt.imshow(terrain_map, cmap='viridis')
    plt.colorbar(label='Learned Terrain Prior')
    plt.title(f'Learned Terrain Prior Map - {dataset_name}')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save, f'terrain_prior_map_{dataset_name.lower()}.png'))
    plt.close()

    # DEM/Slope according to the EXPLICIT configured terrain channel indices.
    terrain_indices = normalize_channel_indices(config.terrain_channel_indices, imgs.shape[1])
    terrain = imgs[0, list(terrain_indices)].numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(terrain[0], cmap='terrain')
    axes[0].set_title(f'Terrain channel {terrain_indices[0]} (expected DEM)')
    axes[1].imshow(terrain[1], cmap='terrain')
    axes[1].set_title(f'Terrain channel {terrain_indices[1]} (expected Slope)')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(save, f'terrain_input_channels_{dataset_name.lower()}.png'))
    plt.close()

    # Collect more than one batch where possible for meaningful t-SNE.
    z, terrain_embedding, labels = collect_embeddings_for_visualization(model, loader)

    terrain_proj = safe_tsne(terrain_embedding)
    if terrain_proj is not None:
        plt.figure(figsize=(7, 6))
        plt.scatter(
            terrain_proj[labels == 0, 0], terrain_proj[labels == 0, 1],
            label='Normal', alpha=0.6,
        )
        plt.scatter(
            terrain_proj[labels == 1, 0], terrain_proj[labels == 1, 1],
            label='Landslide', alpha=0.6,
        )
        plt.title(f't-SNE of Terrain Embeddings - {dataset_name}')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save, f'terrain_embedding_tsne_{dataset_name.lower()}.png'))
        plt.close()

    latent_proj = safe_tsne(z)
    if latent_proj is not None:
        plt.figure(figsize=(7, 6))
        plt.scatter(
            latent_proj[labels == 0, 0], latent_proj[labels == 0, 1],
            label='Normal', alpha=0.6,
        )
        plt.scatter(
            latent_proj[labels == 1, 0], latent_proj[labels == 1, 1],
            label='Landslide', alpha=0.6,
        )
        plt.title(f't-SNE of Terrain-guided 512-D Latent Space - {dataset_name}')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save, f'terrain_guided_latent_tsne_{dataset_name.lower()}.png'))
        plt.close()


# =============================================================================
# 12. Main
# =============================================================================
def main():
    start_time = time.time()
    set_seed(42)

    print("=" * 70)
    print("Deep SVDD for Landslide4Sense")
    print("Terrain Prior + Feature-Channel Attention | Corrected Version")
    print("=" * 70)
    print(f"设备: {config.device}")
    print(f"结果保存目录: {os.path.abspath(config.save_dir)}")
    print(f"最终Test开关 enable_final_test = {config.enable_final_test}")
    print(
        "科学说明: SVDD阶段使用异常标签，因此该实现属于带监督异常约束的"
        "Deep-SVDD-style异常检测，不应写成纯无监督Deep SVDD。"
    )

    # -------------------------------------------------------------------------
    # 1. Load data + direct leakage audit
    # -------------------------------------------------------------------------
    (
        (train_imgs, train_annos, train_labels),
        (val_imgs, val_annos, val_labels),
        (test_imgs, test_annos, test_labels),
    ) = load_data_with_validation(config.data_root)

    # Explicit channel-assumption check.
    terrain_idx = normalize_channel_indices(config.terrain_channel_indices, config.in_channels)
    print(f"\n当前地形通道索引假设: {terrain_idx}（请确认它们确实是DEM/Slope）")
    if config.rgb_indices is None:
        print("RGB通道未硬编码：可视化将使用非地形的前三个通道并明确标记为Pseudo-RGB。")
    else:
        rgb_idx = normalize_channel_indices(config.rgb_indices, config.in_channels)
        print(f"当前RGB通道索引设置: {rgb_idx}")

    # -------------------------------------------------------------------------
    # 2. Shared data stores - each split preloaded only ONCE
    # -------------------------------------------------------------------------
    is_windows = platform.system() == 'Windows'
    num_workers = 0 if is_windows else min(8, max(1, (os.cpu_count() or 2) // 2))
    pin_memory = torch.cuda.is_available()

    print(f"\n系统: {platform.system()} | DataLoader num_workers={num_workers}")
    print(f"共享RAM预加载: {config.preload_to_ram}")

    train_store = SharedH5Store(
        train_imgs, train_annos,
        preload_to_ram=config.preload_to_ram,
        name='Train',
    )
    val_store = SharedH5Store(
        val_imgs, val_annos,
        preload_to_ram=config.preload_to_ram,
        name='Validation',
    )

    # In development mode we DO NOT even preload Test into RAM.
    test_store = None
    if config.enable_final_test:
        test_store = SharedH5Store(
            test_imgs, test_annos,
            preload_to_ram=config.preload_to_ram,
            name='Test',
        )

    train_ae_dataset = LandslideImageDataset(
        train_imgs, train_annos, train_labels,
        use_augmentation=True,
        only_normal=True,
        shared_store=train_store,
    )
    train_svdd_dataset = LandslideImageDataset(
        train_imgs, train_annos, train_labels,
        use_augmentation=True,
        shared_store=train_store,
    )
    center_init_dataset = LandslideImageDataset(
        train_imgs, train_annos, train_labels,
        use_augmentation=False,
        only_normal=True,
        shared_store=train_store,
    )
    val_dataset = LandslideImageDataset(
        val_imgs, val_annos, val_labels,
        use_augmentation=False,
        shared_store=val_store,
    )

    test_dataset = None
    if config.enable_final_test:
        test_dataset = LandslideImageDataset(
            test_imgs, test_annos, test_labels,
            use_augmentation=False,
            shared_store=test_store,
        )

    print("\nDataset Info:")
    print(f"AE Pre-train (Train Normal Only): {len(train_ae_dataset)}")
    print(f"SVDD Train (Normal + Landslide): {len(train_svdd_dataset)}")
    print(f"Center Init (Train Normal Only): {len(center_init_dataset)}")
    print(f"Validation: {len(val_dataset)} | Landslide={int(np.sum(val_labels))}")
    if test_dataset is not None:
        print(f"Test: {len(test_dataset)} | Landslide={int(np.sum(test_labels))}")
    else:
        print("Test: 未进入推理/预加载（开发模式，防止反复查看Test造成评估污染）")

    loader_kwargs = dict(
        batch_size=config.batch_size,
        num_workers=num_workers,
        collate_fn=custom_collate,
        pin_memory=pin_memory,
    )

    train_ae_loader = DataLoader(
        train_ae_dataset,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    train_svdd_loader = DataLoader(
        train_svdd_dataset,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    center_loader = DataLoader(
        center_init_dataset,
        shuffle=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = None
    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            shuffle=False,
            **loader_kwargs,
        )

    # -------------------------------------------------------------------------
    # 3. Autoencoder pre-training
    # -------------------------------------------------------------------------
    autoencoder = Autoencoder()
    autoencoder, ae_train_loss, ae_val_loss = train_autoencoder(
        autoencoder,
        train_ae_loader,
        val_loader,
    )

    # FIX: preserve an independent AE snapshot for reconstruction visualization.
    # SVDD training will NOT mutate this snapshot.
    ae_snapshot = copy.deepcopy(autoencoder).cpu().eval()

    # FIX: DeepSVDD receives an independent copy of the pretrained Encoder.
    # This removes hidden parameter-sharing side effects with the AE visualization model.
    svdd_encoder = copy.deepcopy(autoencoder.encoder).cpu()

    # Free training AE GPU memory; the snapshot is on CPU.
    autoencoder = autoencoder.cpu()
    del autoencoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 4. Center initialization + Deep SVDD training
    # -------------------------------------------------------------------------
    svdd_model = DeepSVDD(encoder=svdd_encoder, center=None)
    svdd_model = svdd_model.to(config.device)
    svdd_model.init_center(center_loader, config.device)

    (
        svdd_model,
        svdd_train_loss,
        svdd_val_loss,
        svdd_val_auc,
        svdd_val_recall,
    ) = train_deep_svdd(
        svdd_model,
        train_svdd_loader,
        val_loader,
    )

    # -------------------------------------------------------------------------
    # 5. Validation threshold selection
    # -------------------------------------------------------------------------
    val_results = search_threshold_on_val(
        svdd_model,
        val_loader,
        target_recall=config.target_recall,
        return_features=True,
    )
    fixed_threshold = val_results['best_threshold']

    # -------------------------------------------------------------------------
    # 6. Optional ONE-TIME final Test
    # -------------------------------------------------------------------------
    test_results = None
    if config.enable_final_test:
        print("\n" + "!" * 70)
        print("FINAL TEST MODE 已开启：请确保模型/超参数已经冻结，不再根据Test结果改模型。")
        print("!" * 70)
        test_results = evaluate_with_fixed_threshold(
            svdd_model,
            test_loader,
            threshold=fixed_threshold,
            dataset_name='Test Set',
            return_features=True,
        )
    else:
        print("\n" + "-" * 70)
        print("开发模式：本次运行没有对Test做模型推理。")
        print("当模型与所有超参数完全冻结后，将 Config.enable_final_test 改为 True，")
        print("再进行一次最终独立Test。")
        print("-" * 70)

    # -------------------------------------------------------------------------
    # 7. Export + visualizations
    # -------------------------------------------------------------------------
    export_ablation_results(val_results, test_results)

    visualize_all(
        svdd_model,
        ae_snapshot,
        val_loader,
        val_results,
        ae_train_loss,
        ae_val_loss,
        svdd_train_loss,
        svdd_val_loss,
        svdd_val_auc,
        test_loader=test_loader,
        test_results=test_results,
    )

    interp_loader = test_loader if test_loader is not None else val_loader
    interp_name = 'Test' if test_loader is not None else 'Validation'
    visualize_terrain_spectral(
        svdd_model,
        interp_loader,
        dataset_name=interp_name,
    )

    # -------------------------------------------------------------------------
    # 8. Final console summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"所有结果保存至: {os.path.abspath(config.save_dir)}")
    print("\nValidation performance:")
    print(f"    AUC              = {val_results['auc']:.4f}")
    print(f"    Landslide Recall = {val_results['recall_anomaly']:.4f}")
    print(f"    Normal Recall    = {val_results['recall_normal']:.4f}")
    print(f"    Accuracy         = {val_results['accuracy']:.4f}")
    print(f"    F1-Score         = {val_results['f1']:.4f}")
    print(f"    AUPRC            = {val_results['auprc']:.4f}")
    print(f"    Threshold        = {val_results['best_threshold']:.6f}")

    if test_results is not None:
        print("\nFINAL independent Test performance (fixed Validation threshold):")
        print(f"    AUC              = {test_results['auc']:.4f}")
        print(f"    Landslide Recall = {test_results['recall_anomaly']:.4f}")
        print(f"    Normal Recall    = {test_results['recall_normal']:.4f}")
        print(f"    Accuracy         = {test_results['accuracy']:.4f}")
        print(f"    F1-Score         = {test_results['f1']:.4f}")
        print(f"    AUPRC            = {test_results['auprc']:.4f}")

    total_time = time.time() - start_time
    print(f"\n总运行时间: {total_time / 60:.2f} 分钟")

    del ae_snapshot, svdd_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Original entry point intentionally disabled.
# The controlled FULL-only Phase-A/Phase-B runner is appended below.
# =============================================================================
# CONTROLLED COMPARISON RERUN — PROPOSED FULL ONLY
# =============================================================================
#
# Purpose:
#   Re-run the user's FINAL Full model using the SAME two-phase prototype used by
#   the seven-baseline comparison:
#
#       Phase A: Train + Validation ONLY
#                -> train exact final Autoencoder
#                -> initialize exact final hypersphere center
#                -> train exact final semi-supervised Deep-SVDD-style model
#                -> select best checkpoint by Validation ROC-AUC
#                -> select operating threshold on Validation
#                -> freeze checkpoint + center + threshold
#
#       Phase B: Final Test ONLY
#                -> starts only after Phase A freeze marker exists
#                -> reconstructs the exact final Encoder + DeepSVDD
#                -> loads the frozen best checkpoint including center
#                -> uses the frozen Validation threshold
#                -> NO training / NO center recomputation / NO threshold tuning
#
# What is NOT changed from the user's FINAL validation code:
#   * Encoder / Decoder / TerrainPriorExtractor / feature-channel attention
#   * Autoencoder pretraining objective and weights
#   * Deep-SVDD-style loss: normal compactness + anomaly margin
#   * svdd_lambda=0.6, margin=2.0
#   * AE/SVDD optimizer and scheduler settings
#   * epoch counts and patience
#   * seed=42
#   * 14-channel input and 128x128 preprocessing
#   * >0.05 raw-mask binarization and >5% image-level Landslide rule
#   * best SVDD checkpoint selected by Validation ROC-AUC
#   * Validation threshold rule: Recall >= 0.85, then minimum FPR
#
# The only changes are experiment orchestration and output bookkeeping so that
# the Full model follows the same "Validation freeze -> independent Test" shell
# as the comparison baselines.
# =============================================================================


COMPARISON_BASE_DIR = Path(__file__).resolve().parent
FULL_ONLY_ROOT = (
    COMPARISON_BASE_DIR
    / "anomaly_baselines_redesign_results"
    / "proposed_full"
    / "seed_42"
)

RUN_FINAL_TEST_AFTER_VALIDATION_FREEZE = True
MAKE_VALIDATION_VISUALIZATIONS = True

EXPECTED_TEST_N = 800
EXPECTED_TEST_POSITIVE = 71
EXPECTED_TEST_NEGATIVE = 729


def _set_full_only_output_root():
    """Redirect the unchanged final-model training code to the comparison output folder."""
    config.save_dir = str(FULL_ONLY_ROOT)
    os.makedirs(config.save_dir, exist_ok=True)


def _paper_metric_row(method_name, learning_strategy, results, threshold, dataset_name):
    """Convert the final-model result dictionary to the same paper columns as baselines."""
    cm = np.asarray(results["confusion_matrix"], dtype=np.int64)
    tn, fp, fn, tp = cm.ravel()

    recall = float(results["recall_anomaly"])
    specificity = float(results["recall_normal"])
    precision = float(results["precision"])
    f1 = float(results["f1"])
    accuracy = float(results["accuracy"])
    auc = float(results["auc"])
    auprc = float(results["auprc"])

    balanced_accuracy = 0.5 * (recall + specificity)
    npv = tn / (tn + fn) if (tn + fn) else 0.0

    denom = (
        (tp + fp)
        * (tp + fn)
        * (tn + fp)
        * (tn + fn)
    )
    mcc = (
        (tp * tn - fp * fn) / np.sqrt(float(denom))
        if denom > 0
        else 0.0
    )

    labels = np.asarray(results["all_labels"], dtype=np.int64)

    return {
        "Method": method_name,
        "Learning_Strategy": learning_strategy,
        "Dataset": dataset_name,
        "N": int(len(labels)),
        "Normal_N": int((labels == 0).sum()),
        "Landslide_N": int((labels == 1).sum()),
        "Threshold": float(threshold),
        "ROC_AUC": auc,
        "AUPRC": auprc,
        "Accuracy": accuracy,
        "Balanced_Accuracy": float(balanced_accuracy),
        "Landslide_Recall": recall,
        "Specificity": specificity,
        "Precision": precision,
        "NPV": float(npv),
        "F1": f1,
        "MCC": float(mcc),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Threshold_Source": "Validation",
    }


def _save_one_row_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _save_frozen_artifact(val_row):
    artifact = {
        "model_name": "proposed_full",
        "learning_strategy": (
            "Terrain-prior enhanced semi-supervised Deep-SVDD-style anomaly learning"
        ),
        "seed": 42,
        "data_root": config.data_root,
        "img_size": config.img_size,
        "in_channels": config.in_channels,
        "terrain_channel_indices": list(
            normalize_channel_indices(
                config.terrain_channel_indices,
                config.in_channels,
            )
        ),
        "mask_pixel_threshold": config.mask_pixel_threshold,
        "landslide_area_ratio_threshold": config.landslide_area_ratio_threshold,
        "target_recall": config.target_recall,
        "svdd_lambda": config.svdd_lambda,
        "svdd_margin": config.svdd_margin,
        "dropout_rate": config.dropout_rate,
        "fixed_validation_threshold": float(val_row["Threshold"]),
        "checkpoint": "best_deep_svdd.pth",
        "checkpoint_selection": "highest Validation ROC-AUC",
        "threshold_selection": (
            "Validation Recall >= 0.85, then minimum FPR; Youden fallback"
        ),
        "validation_metrics": {
            key: val_row[key]
            for key in [
                "ROC_AUC",
                "AUPRC",
                "Accuracy",
                "Balanced_Accuracy",
                "Landslide_Recall",
                "Specificity",
                "Precision",
                "NPV",
                "F1",
                "MCC",
                "TN",
                "FP",
                "FN",
                "TP",
            ]
        },
    }

    artifact_path = FULL_ONLY_ROOT / "frozen_artifact.json"
    with open(artifact_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    freeze_marker = FULL_ONLY_ROOT / "VALIDATION_COMPLETE_DO_NOT_TUNE_ON_TEST.txt"
    with open(freeze_marker, "w", encoding="utf-8") as f:
        f.write("PROPOSED FULL — TRAIN + VALIDATION COMPLETE.\n")
        f.write("Checkpoint, hypersphere center, architecture, hyperparameters and threshold are frozen.\n")
        f.write(f"Checkpoint: {FULL_ONLY_ROOT / 'best_deep_svdd.pth'}\n")
        f.write(f"Frozen Validation threshold: {val_row['Threshold']:.12g}\n")
        f.write("Final Test must not retrain, recompute center, or search a new threshold.\n")

    return artifact_path, freeze_marker


def _collect_train_and_validation_only():
    """Phase A deliberately does NOT enumerate or load Test."""
    train_img_dir = os.path.join(config.data_root, "images", "train")
    train_anno_dir = os.path.join(config.data_root, "annotations", "train")
    val_img_dir = os.path.join(config.data_root, "images", "validation")
    val_anno_dir = os.path.join(config.data_root, "annotations", "validation")

    for d in [train_img_dir, train_anno_dir, val_img_dir, val_anno_dir]:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"目录不存在：{d}")

    print("加载 Train（Phase A）...")
    train_imgs, train_annos, train_labels = collect_pairs(
        train_img_dir,
        train_anno_dir,
    )

    print("加载 Validation（Phase A）...")
    val_imgs, val_annos, val_labels = collect_pairs(
        val_img_dir,
        val_anno_dir,
    )

    print("\nPhase A dataset statistics:")
    print(
        f"Train: N={len(train_labels)} | "
        f"Landslide={int(np.sum(train_labels == 1))} | "
        f"Normal={int(np.sum(train_labels == 0))}"
    )
    print(
        f"Validation: N={len(val_labels)} | "
        f"Landslide={int(np.sum(val_labels == 1))} | "
        f"Normal={int(np.sum(val_labels == 0))}"
    )
    print("Test access during Phase A: NO")

    return (
        train_imgs,
        train_annos,
        train_labels,
        val_imgs,
        val_annos,
        val_labels,
    )


def run_full_validation_phase():
    """Exact final Full-model training logic inside the comparison experiment shell."""
    _set_full_only_output_root()
    set_seed(42)

    start = time.time()

    print("\n" + "=" * 100)
    print("PROPOSED FULL ONLY — PHASE A: TRAIN + VALIDATION")
    print("=" * 100)
    print(f"Device         : {config.device}")
    print(f"Data root      : {config.data_root}")
    print(f"Output         : {FULL_ONLY_ROOT.resolve()}")
    print("Model          : FINAL Terrain Prior + Feature-Channel Attention + Deep-SVDD-style")
    print("Test access    : NO")
    print("=" * 100)

    (
        train_imgs,
        train_annos,
        train_labels,
        val_imgs,
        val_annos,
        val_labels,
    ) = _collect_train_and_validation_only()

    terrain_idx = normalize_channel_indices(
        config.terrain_channel_indices,
        config.in_channels,
    )
    print(f"Terrain channel indices: {terrain_idx}")

    is_windows = platform.system() == "Windows"
    num_workers = (
        0
        if is_windows
        else min(8, max(1, (os.cpu_count() or 2) // 2))
    )
    pin_memory = torch.cuda.is_available()

    # Same SharedH5Store / LandslideImageDataset used by the user's final code.
    train_store = SharedH5Store(
        train_imgs,
        train_annos,
        preload_to_ram=config.preload_to_ram,
        name="Train",
    )
    val_store = SharedH5Store(
        val_imgs,
        val_annos,
        preload_to_ram=config.preload_to_ram,
        name="Validation",
    )

    train_ae_dataset = LandslideImageDataset(
        train_imgs,
        train_annos,
        train_labels,
        use_augmentation=True,
        only_normal=True,
        shared_store=train_store,
    )
    train_svdd_dataset = LandslideImageDataset(
        train_imgs,
        train_annos,
        train_labels,
        use_augmentation=True,
        shared_store=train_store,
    )
    center_init_dataset = LandslideImageDataset(
        train_imgs,
        train_annos,
        train_labels,
        use_augmentation=False,
        only_normal=True,
        shared_store=train_store,
    )
    val_dataset = LandslideImageDataset(
        val_imgs,
        val_annos,
        val_labels,
        use_augmentation=False,
        shared_store=val_store,
    )

    loader_kwargs = dict(
        batch_size=config.batch_size,
        num_workers=num_workers,
        collate_fn=custom_collate,
        pin_memory=pin_memory,
    )

    train_ae_loader = DataLoader(
        train_ae_dataset,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    train_svdd_loader = DataLoader(
        train_svdd_dataset,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    center_loader = DataLoader(
        center_init_dataset,
        shuffle=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    print("\nDataset views:")
    print(f"AE Train Normal Only : {len(train_ae_dataset)}")
    print(f"SVDD Train All       : {len(train_svdd_dataset)}")
    print(f"Center Init Normal   : {len(center_init_dataset)}")
    print(f"Validation           : {len(val_dataset)}")

    # -------------------------------------------------------------------------
    # Exact FINAL Autoencoder pretraining
    # -------------------------------------------------------------------------
    autoencoder = Autoencoder()
    autoencoder, ae_train_loss, ae_val_loss = train_autoencoder(
        autoencoder,
        train_ae_loader,
        val_loader,
    )

    # Preserve the exact final-code behavior: independent AE snapshot and
    # independent copied pretrained encoder for SVDD.
    ae_snapshot = copy.deepcopy(autoencoder).cpu().eval()
    svdd_encoder = copy.deepcopy(autoencoder.encoder).cpu()

    autoencoder = autoencoder.cpu()
    del autoencoder

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Exact FINAL center initialization + Deep-SVDD-style training
    # -------------------------------------------------------------------------
    svdd_model = DeepSVDD(
        encoder=svdd_encoder,
        center=None,
    ).to(config.device)

    svdd_model.init_center(
        center_loader,
        config.device,
    )

    (
        svdd_model,
        svdd_train_loss,
        svdd_val_loss,
        svdd_val_auc,
        svdd_val_recall,
    ) = train_deep_svdd(
        svdd_model,
        train_svdd_loader,
        val_loader,
    )

    # -------------------------------------------------------------------------
    # Exact FINAL Validation operating-threshold rule
    # -------------------------------------------------------------------------
    val_results = search_threshold_on_val(
        svdd_model,
        val_loader,
        target_recall=config.target_recall,
        return_features=True,
    )

    fixed_threshold = float(
        val_results["best_threshold"]
    )

    val_row = _paper_metric_row(
        method_name="proposed_full",
        learning_strategy=(
            "Terrain-prior enhanced semi-supervised Deep-SVDD-style anomaly learning"
        ),
        results=val_results,
        threshold=fixed_threshold,
        dataset_name="Validation",
    )

    _save_one_row_csv(
        FULL_ONLY_ROOT / "validation_metrics.csv",
        val_row,
    )

    artifact_path, freeze_marker = _save_frozen_artifact(
        val_row
    )

    # Keep the user's original result export for traceability.
    export_ablation_results(
        val_results,
        test_results=None,
    )

    if MAKE_VALIDATION_VISUALIZATIONS:
        visualize_all(
            svdd_model,
            ae_snapshot,
            val_loader,
            val_results,
            ae_train_loss,
            ae_val_loss,
            svdd_train_loss,
            svdd_val_loss,
            svdd_val_auc,
            test_loader=None,
            test_results=None,
        )

        visualize_terrain_spectral(
            svdd_model,
            val_loader,
            dataset_name="Validation",
        )

    print("\n" + "=" * 100)
    print("PROPOSED FULL — VALIDATION FROZEN")
    print("=" * 100)
    print(f"Validation ROC-AUC : {val_row['ROC_AUC']:.4f}")
    print(f"Validation AUPRC   : {val_row['AUPRC']:.4f}")
    print(f"Validation BA      : {val_row['Balanced_Accuracy']:.4f}")
    print(f"Validation Recall  : {val_row['Landslide_Recall']:.4f}")
    print(f"Validation Spec    : {val_row['Specificity']:.4f}")
    print(f"Validation F1      : {val_row['F1']:.4f}")
    print(f"Validation MCC     : {val_row['MCC']:.4f}")
    print(f"Frozen threshold   : {fixed_threshold:.12g}")
    print(f"Checkpoint         : {(FULL_ONLY_ROOT / 'best_deep_svdd.pth').resolve()}")
    print(f"Frozen artifact    : {artifact_path.resolve()}")
    print(f"Freeze marker      : {freeze_marker.resolve()}")
    print(f"Phase A runtime    : {(time.time() - start)/60:.2f} min")
    print("=" * 100)

    del ae_snapshot, svdd_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return val_row


def _load_test_only():
    """Phase B enumerates Test for the first time."""
    test_img_dir = os.path.join(config.data_root, "images", "test")
    test_anno_dir = os.path.join(config.data_root, "annotations", "test")

    for d in [test_img_dir, test_anno_dir]:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"目录不存在：{d}")

    print("加载 FINAL TEST（Phase B only）...")
    test_imgs, test_annos, test_labels = collect_pairs(
        test_img_dir,
        test_anno_dir,
    )

    n_pos = int(np.sum(test_labels == 1))
    n_neg = int(np.sum(test_labels == 0))

    print(
        f"Test: N={len(test_labels)} | "
        f"Landslide={n_pos} | Normal={n_neg}"
    )

    if (
        len(test_labels) != EXPECTED_TEST_N
        or n_pos != EXPECTED_TEST_POSITIVE
        or n_neg != EXPECTED_TEST_NEGATIVE
    ):
        raise RuntimeError(
            "Final Test statistics changed. "
            f"Current N={len(test_labels)}, Landslide={n_pos}, Normal={n_neg}; "
            f"expected N={EXPECTED_TEST_N}, Landslide={EXPECTED_TEST_POSITIVE}, "
            f"Normal={EXPECTED_TEST_NEGATIVE}."
        )

    return test_imgs, test_annos, test_labels


def run_full_final_test_phase():
    """Independent frozen Test evaluation using ONLY the Phase-A checkpoint/center/threshold."""
    _set_full_only_output_root()

    freeze_marker = (
        FULL_ONLY_ROOT
        / "VALIDATION_COMPLETE_DO_NOT_TUNE_ON_TEST.txt"
    )
    artifact_path = FULL_ONLY_ROOT / "frozen_artifact.json"
    checkpoint_path = FULL_ONLY_ROOT / "best_deep_svdd.pth"

    for p in [freeze_marker, artifact_path, checkpoint_path]:
        if not p.exists():
            raise FileNotFoundError(
                "Final Test is blocked because a frozen Phase-A artifact is missing:\n"
                f"{p}"
            )

    with open(
        artifact_path,
        "r",
        encoding="utf-8",
    ) as f:
        artifact = json.load(f)

    threshold = float(
        artifact["fixed_validation_threshold"]
    )

    print("\n" + "=" * 100)
    print("PROPOSED FULL ONLY — PHASE B: FINAL TEST")
    print("=" * 100)
    print("Training              : NO")
    print("Validation inference   : NO")
    print("Center recomputation   : NO")
    print("Threshold search       : NO")
    print(f"Frozen threshold       : {threshold:.12g}")
    print(f"Frozen checkpoint      : {checkpoint_path.resolve()}")
    print("=" * 100)

    test_imgs, test_annos, test_labels = _load_test_only()

    test_store = SharedH5Store(
        test_imgs,
        test_annos,
        preload_to_ram=config.preload_to_ram,
        name="Final Test",
    )

    test_dataset = LandslideImageDataset(
        test_imgs,
        test_annos,
        test_labels,
        use_augmentation=False,
        shared_store=test_store,
    )

    is_windows = platform.system() == "Windows"
    num_workers = (
        0
        if is_windows
        else min(8, max(1, (os.cpu_count() or 2) // 2))
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=custom_collate,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    # Rebuild EXACT final architecture; DO NOT copy anything from Train/Validation RAM.
    model = DeepSVDD(
        encoder=Encoder(),
        center=None,
    )

    state = load_state_dict_compat(
        str(checkpoint_path),
        config.device,
    )

    if "center" not in state:
        raise RuntimeError(
            "Frozen checkpoint does not contain the hypersphere center. "
            "Final Test refuses to recompute it."
        )

    model.load_state_dict(
        state,
        strict=True,
    )
    model = model.to(config.device)
    model.eval()

    test_results = evaluate_with_fixed_threshold(
        model,
        test_loader,
        threshold=threshold,
        dataset_name="Final Test",
        return_features=True,
    )

    test_row = _paper_metric_row(
        method_name="proposed_full",
        learning_strategy=(
            "Terrain-prior enhanced semi-supervised Deep-SVDD-style anomaly learning"
        ),
        results=test_results,
        threshold=threshold,
        dataset_name="Test",
    )

    _save_one_row_csv(
        FULL_ONLY_ROOT / "FINAL_TEST_metrics.csv",
        test_row,
    )

    # Per-sample predictions in the same deterministic sorted dataset order.
    scores = np.asarray(
        test_results["all_scores"],
        dtype=np.float64,
    )
    labels = np.asarray(
        test_results["all_labels"],
        dtype=np.int64,
    )
    pred = (scores >= threshold).astype(np.int64)

    with open(
        FULL_ONLY_ROOT / "FINAL_TEST_predictions.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "index",
            "image_path",
            "true_label",
            "anomaly_score",
            "frozen_validation_threshold",
            "pred_label",
            "correct",
        ])
        for i in range(len(labels)):
            writer.writerow([
                i,
                test_imgs[i],
                int(labels[i]),
                float(scores[i]),
                float(threshold),
                int(pred[i]),
                int(pred[i] == labels[i]),
            ])

    # Combined Validation + Test table.
    val_csv = FULL_ONLY_ROOT / "validation_metrics.csv"
    if val_csv.exists():
        val_df = pd.read_csv(val_csv)
        test_df = pd.DataFrame([test_row])
        pd.concat(
            [val_df, test_df],
            ignore_index=True,
            sort=False,
        ).to_csv(
            FULL_ONLY_ROOT / "VALIDATION_AND_TEST_PROPOSED_FULL.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print("\n" + "=" * 100)
    print("PROPOSED FULL — FINAL TEST COMPLETE")
    print("=" * 100)
    print(f"ROC-AUC           : {test_row['ROC_AUC']:.4f}")
    print(f"AUPRC             : {test_row['AUPRC']:.4f}")
    print(f"Balanced Accuracy : {test_row['Balanced_Accuracy']:.4f}")
    print(f"Landslide Recall  : {test_row['Landslide_Recall']:.4f}")
    print(f"Specificity       : {test_row['Specificity']:.4f}")
    print(f"F1                : {test_row['F1']:.4f}")
    print(f"MCC               : {test_row['MCC']:.4f}")
    print(f"Threshold          : {threshold:.12g} (from Validation, frozen)")
    print(f"Results folder     : {FULL_ONLY_ROOT.resolve()}")
    print("=" * 100)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return test_row


def controlled_full_only_main():
    total_start = time.time()

    _set_full_only_output_root()

    print("\n" + "#" * 100)
    print("CONTROLLED COMPARISON RERUN — PROPOSED FULL ONLY")
    print("#" * 100)
    print(
        "This uses the user's FINAL Full-model architecture/loss/training settings, "
        "but follows the same Phase-A Validation-freeze -> Phase-B Test shell "
        "as the seven-method comparison experiment."
    )
    print("#" * 100)

    run_full_validation_phase()

    if RUN_FINAL_TEST_AFTER_VALIDATION_FREEZE:
        run_full_final_test_phase()
    else:
        print(
            "\nFinal Test is disabled. "
            "Set RUN_FINAL_TEST_AFTER_VALIDATION_FREEZE=True only after Phase A is frozen."
        )

    print(
        f"\nTOTAL FULL-ONLY RERUN TIME: "
        f"{(time.time() - total_start)/60:.2f} min"
    )


if __name__ == "__main__":
    controlled_full_only_main()
