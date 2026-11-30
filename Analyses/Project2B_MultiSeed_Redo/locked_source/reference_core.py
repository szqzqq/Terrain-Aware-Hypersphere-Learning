"""Exact copied definitions from the audited Full source; no original module import.
No source-directory creation, training, or evaluation runs at import time.
See reference/definition_manifest.json for AST correspondence.
"""
import hashlib
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from scipy.ndimage import zoom
from tqdm import tqdm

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

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


