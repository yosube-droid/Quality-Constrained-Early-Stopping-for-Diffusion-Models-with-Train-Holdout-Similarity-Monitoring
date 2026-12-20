import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CelebA, ImageFolder
from tqdm import tqdm


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def make_device(device_arg):
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SyntheticDataset(Dataset):
    def __init__(self, n, size=32, seed=42):
        g = torch.Generator().manual_seed(seed)
        centers = torch.tensor([[-2.0, -1.0], [1.5, 1.2], [-1.0, 2.0]])
        labels = torch.randint(0, 3, (n,), generator=g)
        points = centers[labels] + 0.45 * torch.randn(n, 2, generator=g)
        self.points = points
        axis = torch.linspace(-4, 4, size)
        grid_x, grid_y = torch.meshgrid(axis, axis, indexing="ij")
        dx = grid_x[None] - points[:, 0, None, None]
        dy = grid_y[None] - points[:, 1, None, None]
        self.images = (torch.exp(-(dx.square() + dy.square()) / 0.8)
                       .unsqueeze(1) * 2 - 1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], torch.tensor(0)


class FlatImageDataset(Dataset):
    """Memuat citra langsung dari folder atau seluruh subfolder batch."""
    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, root, transform=None):
        self.root = str(Path(root).resolve())
        self.transform = transform
        root_path = Path(self.root)
        paths = sorted(
            path for path in root_path.rglob("*")
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"Tidak ada file gambar yang didukung di {root_path}")
        self.paths = paths
        self.samples = [(str(path), 0) for path in paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image

        image = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, 0


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        if dim < 2:
            raise ValueError("Dimensi embedding waktu harus sedikitnya dua")

    def forward(self, time):
        half = (self.dim + 1) // 2
        freqs = torch.exp(
            torch.arange(half, device=time.device)
            * -(math.log(10000.0) / max(half - 1, 1))
        )
        args = time[:, None].float() * freqs[None]
        embedding = torch.cat((args.sin(), args.cos()), dim=-1)
        return embedding[..., :self.dim]


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SmallUNet(nn.Module):
    def __init__(self, channels=1, width=16):
        super().__init__()
        time_dim = width * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(channels, width, 3, padding=1)
        self.down1 = ResBlock(width, width * 2, time_dim)
        self.down2 = ResBlock(width * 2, width * 2, time_dim)
        self.pool = nn.AvgPool2d(2)
        self.mid = ResBlock(width * 2, width * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(width * 2, width * 2, 2, stride=2)
        self.up2 = ResBlock(width * 4, width * 2, time_dim)
        self.up3 = ResBlock(width * 2, width, time_dim)
        self.out = nn.Conv2d(width, channels, 1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        h1 = self.in_conv(x)
        h2 = self.down1(h1, t)
        h3 = self.down2(self.pool(h2), t)
        h = self.mid(h3, t)
        h = self.up1(h)
        h = self.up2(torch.cat((h, h2), dim=1), t)
        h = F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)
        h = self.up3(h, t)
        return self.out(h)


class DDPM:
    def __init__(self, timesteps=200, device="cpu"):
        self.timesteps = timesteps
        self.device = torch.device(device)
        beta = torch.linspace(1e-4, 0.02, timesteps, device=self.device)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.beta = beta
        self.alpha = alpha
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        shape = (x0.shape[0],) + (1,) * (x0.ndim - 1)
        return (self.sqrt_alpha_bar[t].view(*shape) * x0
                + self.sqrt_one_minus_alpha_bar[t].view(*shape) * noise)

    @torch.no_grad()
    def ddim_sample(self, model, n, channels=1, size=32, steps=50, seed=None):
        model.eval()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(n, channels, size, size, device=self.device,
                        generator=generator)
        indices = torch.linspace(self.timesteps - 1, 0, steps, device=self.device).long()
        for i in range(len(indices)):
            t = indices[i]
            t_batch = torch.full((n,), t.item(), device=self.device, dtype=torch.long)
            eps = model(x, t_batch)
            alpha_bar_t = self.alpha_bar[t]
            x0 = (x - torch.sqrt(1 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
            if i == len(indices) - 1:
                alpha_bar_prev = torch.ones(1, device=self.device)
            else:
                alpha_bar_prev = self.alpha_bar[indices[i + 1]]
            pred_dir = torch.sqrt(1 - alpha_bar_prev) * eps
            x = torch.sqrt(alpha_bar_prev) * x0 + pred_dir
        return x.clamp(-1, 1)


def load_image_dataset(data_dir, size, n_train, n_val, n_test, seed):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    root = Path(data_dir)
    if (root / "celeba" / "img_align_celeba").exists():
        dataset = CelebA(str(root), split="train", download=False, transform=transform)
    elif (root / "img_align_celeba").exists():
        dataset = CelebA(str(root), split="train", download=False, transform=transform)
    elif root.exists():
        # Mendukung folder batch dengan gambar langsung maupun subfolder batch
        # bertingkat; tidak mengharuskan struktur class-folder ImageFolder.
        dataset = FlatImageDataset(str(root), transform=transform)
    else:
        raise FileNotFoundError(
            f"CelebA/ImageFolder not found at {root}. Use --dataset synthetic or --data-dir."
        )
    unique_indices = unique_image_indices(dataset)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(unique_indices), generator=g).tolist()
    needed = n_train + n_val + n_test
    if len(unique_indices) < needed:
        raise ValueError(
            f"Dataset has {len(unique_indices)} unique images after exact deduplication; "
            f"{needed} required"
        )
    selected = [unique_indices[i] for i in perm[:needed]]
    train = selected[:n_train]
    val = selected[n_train:n_train + n_val]
    test = selected[n_train + n_val:needed]
    return (Subset(dataset, train), Subset(dataset, val),
            Subset(dataset, test), n_train)


def unique_image_indices(dataset):
    cache_key = (type(dataset).__name__, str(Path(dataset.root).resolve()), len(dataset))
    if cache_key in _UNIQUE_INDEX_CACHE:
        return _UNIQUE_INDEX_CACHE[cache_key]
    paths = None
    if hasattr(dataset, "samples"):
        paths = [sample[0] for sample in dataset.samples]
    elif hasattr(dataset, "filename"):
        root = Path(dataset.root)
        paths = []
        for name in dataset.filename:
            path = root / name
            if not path.exists():
                path = root / "img_align_celeba" / name
            paths.append(path)
    if paths is None:
        return list(range(len(dataset)))

    seen = set()
    indices = []
    for index, path in enumerate(paths):
        digest = hashlib.sha256()
        with open(path, "rb") as image_file:
            for block in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(block)
        key = digest.digest()
        if key not in seen:
            seen.add(key)
            indices.append(index)
    _UNIQUE_INDEX_CACHE[cache_key] = indices
    return indices


def image_features(images, feature_size=8):
    images = (images + 1) / 2
    pooled = F.adaptive_avg_pool2d(images, (feature_size, feature_size))
    return pooled.flatten(1).cpu().numpy().astype(np.float64)


_INCEPTION_CACHE = {}
_UNIQUE_INDEX_CACHE = {}


def extract_image_features(images, config, device):
    if config["feature_backend"] == "pooled_pixels":
        return image_features(images, config["feature_size"])
    if config["feature_backend"] != "inception":
        raise ValueError(f"Unknown feature backend: {config['feature_backend']}")

    cache_key = str(device)
    if cache_key not in _INCEPTION_CACHE:
        from torchvision.models import Inception_V3_Weights, inception_v3
        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights, transform_input=False)
        model.fc = nn.Identity()
        model.eval().to(device)
        _INCEPTION_CACHE[cache_key] = (model, weights.transforms())
    model, preprocess = _INCEPTION_CACHE[cache_key]

    images = (images + 1) / 2
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(images), config["feature_batch_size"]):
            batch = preprocess(images[start:start + config["feature_batch_size"]])
            outputs.append(model(batch.to(device)).cpu().numpy().astype(np.float64))
    return np.concatenate(outputs, axis=0)


def extract_dataset_features(dataset, count, config, device):
    count = min(count, len(dataset))
    images = collect_images(dataset, count)
    return extract_image_features(images, config, device)


def feature_space_name(config):
    if config["feature_backend"] == "inception":
        return "torchvision-inception-v3-imagenet1k-v1-pool-2048"
    return f"adaptive-average-pool-{config['feature_size']}x{config['feature_size']}"


def nearest_neighbor_feature_statistics(samples, references, ratio_threshold):
    from sklearn.neighbors import NearestNeighbors
    if len(references) < 2:
        raise ValueError("Nearest-neighbor ratio memerlukan sedikitnya dua referensi")
    nn_model = NearestNeighbors(n_neighbors=2).fit(references)
    distances, _ = nn_model.kneighbors(samples)
    ratios = distances[:, 0] / np.maximum(distances[:, 1], 1e-12)
    return float(np.mean(ratios <= ratio_threshold)), float(np.mean(ratios))


def sample_gaussian_mixture_2d(count, seed):
    generator = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-2.0, -1.0], [1.5, 1.2], [-1.0, 2.0]])
    labels = torch.randint(0, len(centers), (count,), generator=generator)
    points = centers[labels] + 0.45 * torch.randn(count, 2, generator=generator)
    return points.numpy().astype(np.float64)


def run_gaussian_2d_smoke(config, output_dir, pilot_seed):
    pool_size = max(2, min(config["reference_pool_size"], config["pilot_train_size"]))
    train_points = sample_gaussian_mixture_2d(pool_size, pilot_seed + 11)
    holdout_points = sample_gaussian_mixture_2d(pool_size, pilot_seed + 12)
    per_seed = []
    for generation_seed in config["sampling_seeds"]:
        samples = sample_gaussian_mixture_2d(
            config["num_samples_per_seed"], pilot_seed + generation_seed
        )
        train_fraction, train_ratio = nearest_neighbor_feature_statistics(
            samples, train_points, config["memory_ratio_threshold"]
        )
        holdout_fraction, holdout_ratio = nearest_neighbor_feature_statistics(
            samples, holdout_points, config["memory_ratio_threshold"]
        )
        per_seed.append({
            "f_mem_train": train_fraction,
            "f_mem_holdout": holdout_fraction,
            "delta_f_mem": train_fraction - holdout_fraction,
            "mean_nndr_train": train_ratio,
            "mean_nndr_holdout": holdout_ratio,
        })
    result = {
        "dataset": "three_component_gaussian_mixture_2d",
        "train_pool_size": pool_size,
        "holdout_pool_size": pool_size,
        "generation_seeds": config["sampling_seeds"],
        "seed_metrics": per_seed,
        "means": summarize_seed_metrics(per_seed, pilot_seed),
        "purpose": "metric and split smoke test; not a trained diffusion-model result",
    }
    (output_dir / "gmm_2d_smoke.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def frechet_distance_from_features(features1, features2):
    if len(features1) < 2 or len(features2) < 2:
        raise ValueError("Frechet distance memerlukan sedikitnya dua sampel per himpunan")
    features1 = np.asarray(features1, dtype=np.float64)
    features2 = np.asarray(features2, dtype=np.float64)
    cov1 = np.atleast_2d(np.cov(features1, rowvar=False, bias=False))
    cov2 = np.atleast_2d(np.cov(features2, rowvar=False, bias=False))

    eigenvalues1, eigenvectors1 = np.linalg.eigh(cov1)
    eigenvalues1 = np.maximum(eigenvalues1, 0.0)
    sqrt_cov1 = (
        eigenvectors1 * np.sqrt(eigenvalues1)[None, :]
    ) @ eigenvectors1.T
    covmean = sqrt_cov1 @ cov2 @ sqrt_cov1
    covmean = (covmean + covmean.T) / 2
    eigenvalues_covmean = np.maximum(np.linalg.eigvalsh(covmean), 0.0)
    trace_covmean = float(np.sqrt(eigenvalues_covmean).sum())
    mean_diff = features1.mean(axis=0) - features2.mean(axis=0)
    trace_cov1 = float(np.trace(cov1))
    trace_cov2 = float(np.trace(cov2))
    return max(float(mean_diff @ mean_diff + trace_cov1 + trace_cov2
                     - 2 * trace_covmean), 0.0)


def polynomial_mmd(features1, features2, degree=3):
    if len(features1) < 2 or len(features2) < 2:
        raise ValueError("KID memerlukan sedikitnya dua sampel per himpunan")
    gamma = 1.0 / features1.shape[1]

    def kernel(a, b):
        return (gamma * (a @ b.T) + 1.0) ** degree

    k_xx = kernel(features1, features1)
    k_yy = kernel(features2, features2)
    k_xy = kernel(features1, features2)
    xx = (k_xx.sum() - np.trace(k_xx)) / (len(features1) * (len(features1) - 1))
    yy = (k_yy.sum() - np.trace(k_yy)) / (len(features2) * (len(features2) - 1))
    return float(xx + yy - 2 * k_xy.mean())


def bootstrap_interval(values, seed):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 1:
        value = float(values[0])
        return value, value
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def summarize_seed_metrics(seed_metrics, seed):
    keys = seed_metrics[0].keys()
    summary = {}
    for key in keys:
        values = [row[key] for row in seed_metrics]
        low, high = bootstrap_interval(values, seed)
        summary[key] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary[f"{key}_ci95"] = [low, high]
    return summary


def collect_images(dataset, count):
    count = min(count, len(dataset))
    return torch.stack([dataset[i][0] for i in range(count)])


def nearest_neighbor_matches(samples, references):
    from sklearn.neighbors import NearestNeighbors
    if len(references) < 2:
        raise ValueError("Nearest-neighbor audit memerlukan sedikitnya dua referensi")
    model = NearestNeighbors(n_neighbors=2).fit(references)
    distances, indices = model.kneighbors(samples)
    ratios = distances[:, 0] / np.maximum(distances[:, 1], 1e-12)
    return distances, indices, ratios


def save_visual_audit(model, ddpm, train_images, holdout_images,
                      train_features, holdout_features, config, device,
                      n_train, seed, update, optimizer, stop_rule, output_dir):
    from torchvision.utils import make_grid, save_image
    sample_tensors = []
    sample_seed_ids = []
    audit_count = min(config["audit_samples_per_seed"],
                      config["num_samples_per_seed"])
    for sample_seed in config["sampling_seeds"]:
        samples = ddpm.ddim_sample(
            model, audit_count, config["channels"], config["image_size"],
            config["ddim_steps"], seed=sample_seed
        ).cpu()
        sample_tensors.append(samples)
        sample_seed_ids.extend([sample_seed] * len(samples))
    samples = torch.cat(sample_tensors, dim=0)
    sample_features = extract_image_features(samples, config, device)
    train_distances, train_indices, train_ratios = nearest_neighbor_matches(
        sample_features, train_features
    )
    holdout_distances, holdout_indices, holdout_ratios = nearest_neighbor_matches(
        sample_features, holdout_features
    )
    extreme = np.flatnonzero(train_ratios <= config["memory_ratio_threshold"])
    if not len(extreme):
        extreme = np.argsort(train_ratios)[:config["audit_max_pairs"]]
    else:
        extreme = extreme[np.argsort(train_ratios[extreme])[:config["audit_max_pairs"]]]

    image_rows = []
    metadata_rows = []
    for sample_index in extreme:
        train_index = int(train_indices[sample_index, 0])
        holdout_index = int(holdout_indices[sample_index, 0])
        image_rows.extend([
            samples[sample_index],
            train_images[train_index],
            holdout_images[holdout_index],
        ])
        metadata_rows.append({
            "sample_index": int(sample_index),
            "generation_seed": int(sample_seed_ids[sample_index]),
            "train_reference_index": train_index,
            "holdout_reference_index": holdout_index,
            "train_nearest_distance": float(train_distances[sample_index, 0]),
            "holdout_nearest_distance": float(holdout_distances[sample_index, 0]),
            "train_nndr": float(train_ratios[sample_index]),
            "holdout_nndr": float(holdout_ratios[sample_index]),
            "meets_extreme_ratio_threshold": bool(
                train_ratios[sample_index] <= config["memory_ratio_threshold"]
            ),
        })

    audit_dir = output_dir / "visual_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    stem = f"n{n_train}_seed{seed}_{optimizer}_{stop_rule}_step{update}"
    grid = make_grid(torch.stack(image_rows), nrow=3, normalize=True,
                     value_range=(-1, 1), padding=4)
    image_path = audit_dir / f"{stem}.png"
    save_image(grid, image_path)
    metadata_path = audit_dir / f"{stem}.json"
    metadata_path.write_text(json.dumps({
        "columns": ["generated", "nearest_train", "nearest_holdout"],
        "feature_space": feature_space_name(config),
        "similarity_pool_size": len(train_features),
        "rows": metadata_rows,
    }, indent=2), encoding="utf-8")
    return str(image_path), str(metadata_path)


def evaluate_checkpoint(model, ddpm, train_reference_features,
                        holdout_similarity_features, quality_reference_features,
                        val_loader, config, device, update, run_seed):
    sample_metrics = []
    feature_rows = []
    for sample_seed in config["sampling_seeds"]:
        samples = ddpm.ddim_sample(
            model, config["num_samples_per_seed"], config["channels"],
            config["image_size"], config["ddim_steps"], seed=sample_seed
        ).cpu()
        sample_features = extract_image_features(samples, config, device)
        train_fraction, train_ratio = nearest_neighbor_feature_statistics(
            sample_features, train_reference_features,
            config["memory_ratio_threshold"]
        )
        holdout_fraction, holdout_ratio = nearest_neighbor_feature_statistics(
            sample_features, holdout_similarity_features,
            config["memory_ratio_threshold"]
        )
        sample_metrics.append({
            "fid": frechet_distance_from_features(sample_features, quality_reference_features),
            "kid": polynomial_mmd(sample_features, quality_reference_features),
            "f_mem_train": train_fraction,
            "f_mem_holdout": holdout_fraction,
            "delta_f_mem": train_fraction - holdout_fraction,
            "mean_nndr_train": train_ratio,
            "mean_nndr_holdout": holdout_ratio,
        })
        feature_rows.append(sample_features)

    metrics = summarize_seed_metrics(sample_metrics, run_seed + update)
    # Report the pooled estimate as a descriptive companion to the per-seed uncertainty.
    pooled_features = np.concatenate(feature_rows, axis=0)
    metrics["fid_pooled"] = frechet_distance_from_features(
        pooled_features, quality_reference_features
    )
    metrics["kid_pooled"] = polynomial_mmd(
        pooled_features, quality_reference_features
    )
    metrics["fid_generation_seed_mean"] = metrics["fid"]
    metrics["kid_generation_seed_mean"] = metrics["kid"]
    metrics["fid"] = metrics["fid_pooled"]
    metrics["kid"] = metrics["kid_pooled"]
    metrics["metric_ci_method"] = (
        "bootstrap over generation-seed block estimates; pooled FID/KID are point estimates"
    )

    model.eval()
    val_loss, val_count = 0.0, 0
    eval_generator = torch.Generator(device=device).manual_seed(
        config["validation_noise_seed"]
    )
    val_timesteps = config["validation_timesteps"]
    with torch.no_grad():
        for images, _ in val_loader:
            images = images.to(device)
            for step in val_timesteps:
                t = torch.full((images.shape[0],), step, dtype=torch.long, device=device)
                noise = torch.randn(images.shape, device=device, generator=eval_generator)
                noisy = ddpm.q_sample(images, t, noise)
                val_loss += F.mse_loss(model(noisy, t), noise).item() * images.shape[0]
                val_count += images.shape[0]
    metrics["val_loss"] = val_loss / max(val_count, 1)
    metrics["generation_seeds"] = list(config["sampling_seeds"])
    metrics["samples_per_generation_seed"] = config["num_samples_per_seed"]
    metrics["similarity_pool_size"] = len(train_reference_features)
    metrics["quality_reference_size"] = len(quality_reference_features)
    metrics["feature_space"] = feature_space_name(config)
    return metrics


def prepare_splits(config, max_train_size, seed):
    if config["dataset"] == "synthetic":
        total = max_train_size + config["num_val"] + config["num_test"]
        dataset = SyntheticDataset(total, config["image_size"], seed)
        generator = torch.Generator().manual_seed(seed + 1)
        permutation = torch.randperm(total, generator=generator).tolist()
        train_idx = permutation[:max_train_size]
        val_idx = permutation[max_train_size:max_train_size + config["num_val"]]
        test_idx = permutation[max_train_size + config["num_val"]:]
        return (Subset(dataset, train_idx), Subset(dataset, val_idx),
                Subset(dataset, test_idx))
    train_set, val_set, test_set, _ = load_image_dataset(
        config["data_dir"], config["image_size"], max_train_size,
        config["num_val"], config["num_test"], seed
    )
    return train_set, val_set, test_set


def prepare_feature_splits(train_pool, val_pool, test_pool, config, device):
    start = time.perf_counter()
    train_features = extract_dataset_features(
        train_pool, len(train_pool), config, device
    )
    val_count = min(
        len(val_pool),
        max(config["quality_reference_size"], config["reference_pool_size"])
    )
    val_features = extract_dataset_features(val_pool, val_count, config, device)
    test_count = min(
        len(test_pool),
        max(config["quality_reference_size"], config["validation_samples"])
    )
    test_features = extract_dataset_features(test_pool, test_count, config, device)
    return {
        "train": train_features,
        "validation": val_features,
        "test": test_features,
        "prep_seconds": time.perf_counter() - start,
    }


def train_one(config, n_train, seed, output_dir, train_pool, val_pool, test_pool,
              feature_splits, calibration=None, pilot=False, stop_rule="combined"):
    seed_everything(seed)
    device = make_device(config["device"])
    train_set = Subset(train_pool, range(n_train))
    val_count = min(len(val_pool), config["validation_samples"])
    val_set = Subset(val_pool, range(val_count))
    reference_count = min(n_train, len(val_pool), config["reference_pool_size"])
    quality_reference_count = min(len(val_pool), config["quality_reference_size"])
    train_reference_images = collect_images(train_set, reference_count)
    holdout_similarity_images = collect_images(val_pool, reference_count)
    train_reference_features = feature_splits["train"][:reference_count]
    validation_features = feature_splits["validation"]
    holdout_similarity_features = validation_features[:reference_count]
    quality_reference_features = validation_features[:quality_reference_count]
    reference_feature_seconds = feature_splits["prep_seconds"]

    loader_generator = torch.Generator().manual_seed(seed + 2)
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True,
        generator=loader_generator
    )
    val_loader = DataLoader(val_set, batch_size=config["batch_size"], shuffle=False)
    model = SmallUNet(config["channels"], config["width"]).to(device)
    ddpm = DDPM(config["timesteps"], device)
    if config["optimizer"].lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                    momentum=0.9, weight_decay=config["weight_decay"])
    elif config["optimizer"].lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                     weight_decay=config["weight_decay"])
    else:
        raise ValueError(f"Unsupported optimizer: {config['optimizer']}")

    max_update = max(config["checkpoints"])
    rows = []
    examples_seen = 0
    update = 0
    loss_since_checkpoint = []
    valid_checkpoints = []
    delta_violation_count = 0
    train_rate_violation_count = 0
    quality_plateau_count = 0
    previous_best_fid = float("inf")
    stop_reason = "maximum_update_reached"
    training_seconds = 0.0
    train_iterator = iter(train_loader)
    pbar = tqdm(total=max_update, desc=f"n={n_train} seed={seed}")

    while update < max_update:
        try:
            images, _ = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            images, _ = next(train_iterator)
        batch_start = time.perf_counter()
        model.train()
        images = images.to(device)
        update += 1
        t = torch.randint(0, ddpm.timesteps, (images.shape[0],), device=device)
        noise = torch.randn_like(images)
        noisy = ddpm.q_sample(images, t, noise)
        predicted = model(noisy, t)
        loss = F.mse_loss(predicted, noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        training_seconds += time.perf_counter() - batch_start
        examples_seen += images.shape[0]
        loss_since_checkpoint.append(float(loss.item()))
        pbar.update(1)

        if update not in config["checkpoints"]:
            continue
        eval_start = time.perf_counter()
        metrics = evaluate_checkpoint(
            model, ddpm, train_reference_features,
            holdout_similarity_features, quality_reference_features, val_loader,
            config, device, update, seed
        )
        evaluation_seconds = time.perf_counter() - eval_start
        fid = metrics["fid"]
        delta = metrics["delta_f_mem"]
        fid_target = calibration.get("quality_fid_target") if calibration else None
        delta_limit = calibration.get("delta_limit") if calibration else None
        if stop_rule == "no-holdout" and calibration:
            meets_constraints = (
                fid <= fid_target
                and metrics["f_mem_train"] <= calibration["train_rate_limit"]
            )
        elif stop_rule == "quality" and calibration:
            meets_constraints = fid <= fid_target
        elif stop_rule == "loss":
            meets_constraints = True
        elif stop_rule == "none":
            meets_constraints = True
        else:
            meets_constraints = (
                fid_target is not None and delta_limit is not None
                and fid <= fid_target and delta <= delta_limit
            )
        row = {
            "update": update,
            "examples_seen": examples_seen,
            "train_loss_last": float(loss.item()),
            "train_loss_checkpoint_mean": float(np.mean(loss_since_checkpoint)),
            "evaluation_seconds": evaluation_seconds,
            "reference_feature_seconds": reference_feature_seconds,
            **metrics,
            "meets_quality_and_similarity_constraints": bool(meets_constraints),
        }
        loss_since_checkpoint = []
        rows.append(row)
        if meets_constraints:
            valid_checkpoints.append(update)

        checkpoint_dir = output_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / (
                f"n{n_train}_seed{seed}_{config['optimizer']}_{stop_rule}_step{update}.pt"
        )
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": {
                "n_train": n_train, "seed": seed, "update": update,
                "examples_seen": examples_seen, "optimizer": config["optimizer"],
                "stop_rule": stop_rule,
                "config": config,
            },
        }, checkpoint_path)
        row["checkpoint"] = str(checkpoint_path)

        if calibration and not pilot:
            delta_violation_count = (
                delta_violation_count + 1 if delta > delta_limit else 0
            )
            train_rate_violation_count = (
                train_rate_violation_count + 1
                if metrics["f_mem_train"] > calibration["train_rate_limit"] else 0
            )
            fid_gain = (
                max(0.0, previous_best_fid - fid)
                if math.isfinite(previous_best_fid) else None
            )
            if fid_gain is not None:
                quality_plateau_count = (
                    quality_plateau_count + 1
                    if fid_gain <= calibration["quality_gain_tolerance"] else 0
                )
            previous_best_fid = min(previous_best_fid, fid)
            row["fid_gain_since_best"] = fid_gain
            row["delta_violation_count"] = delta_violation_count
            row["train_rate_violation_count"] = train_rate_violation_count
            row["quality_plateau_count"] = quality_plateau_count
            if stop_rule == "combined":
                should_stop = (
                    delta_violation_count >= calibration["patience"]
                    and quality_plateau_count >= calibration["patience"]
                )
            elif stop_rule == "no-patience":
                should_stop = (
                    delta > delta_limit
                    and fid_gain is not None
                    and fid_gain <= calibration["quality_gain_tolerance"]
                )
            elif stop_rule == "no-holdout":
                should_stop = (
                    train_rate_violation_count >= calibration["patience"]
                    and quality_plateau_count >= calibration["patience"]
                )
            elif stop_rule == "quality":
                should_stop = (
                    fid <= fid_target
                    and quality_plateau_count >= calibration["patience"]
                )
            elif stop_rule == "loss":
                previous_loss_best = min(
                    (item["val_loss"] for item in rows[:-1]),
                    default=float("inf")
                )
                loss_gain = (
                    max(0.0, previous_loss_best - metrics["val_loss"])
                    if math.isfinite(previous_loss_best) else None
                )
                row["val_loss_gain_since_best"] = loss_gain
                should_stop = (
                    loss_gain is not None
                    and loss_gain <= calibration["quality_gain_tolerance"]
                    and len(rows) >= calibration["patience"] + 1
                )
            elif stop_rule == "none":
                should_stop = False
            else:
                raise ValueError(f"Unknown stopping rule: {stop_rule}")
            row["early_stop_signal"] = should_stop
            if should_stop:
                stop_reason = f"{stop_rule}_early_stopping"
                break

    pbar.close()
    if stop_rule == "loss" and rows:
        selected_row = min(rows, key=lambda item: item["val_loss"])
        selected_update = selected_row["update"]
    elif stop_rule == "none" and rows:
        selected_update = rows[-1]["update"]
    elif stop_rule == "quality" and calibration:
        quality_rows = [
            row for row in rows
            if row["fid"] <= calibration["quality_fid_target"]
        ]
        selected_update = quality_rows[-1]["update"] if quality_rows else None
    else:
        selected_update = valid_checkpoints[-1] if valid_checkpoints else None
    if selected_update is None:
        if pilot:
            selection_note = "pilot_run_does_not_select_final_checkpoint"
        elif calibration is None:
            selection_note = "no_calibration_provided"
        else:
            selection_note = "no_checkpoint_met_selection_constraints"
    elif stop_rule == "no-holdout":
        selection_note = "latest_checkpoint_meeting_quality_and_train_rate_constraints"
    elif stop_rule == "quality":
        selection_note = "latest_checkpoint_meeting_quality_target"
    elif stop_rule == "loss":
        selection_note = "checkpoint_with_lowest_validation_denoising_loss"
    elif stop_rule == "none":
        selection_note = "final_checkpoint_fixed_budget"
    else:
        selection_note = "latest_checkpoint_meeting_both_constraints"
    final_test_metrics = None
    visual_audit_path = None
    visual_audit_metadata_path = None
    visual_audit_seconds = 0.0
    if selected_update is not None and not pilot:
        selected_row = next(row for row in rows if row["update"] == selected_update)
        selected_state = torch.load(
            selected_row["checkpoint"], map_location=device, weights_only=True
        )
        model.load_state_dict(selected_state["model_state_dict"])
        audit_start = time.perf_counter()
        visual_audit_path, visual_audit_metadata_path = save_visual_audit(
            model, ddpm, train_reference_images, holdout_similarity_images,
            train_reference_features, holdout_similarity_features, config,
            device, n_train, seed, selected_update, config["optimizer"],
            stop_rule, output_dir
        )
        visual_audit_seconds = time.perf_counter() - audit_start
        test_count = min(len(test_pool), config["validation_samples"])
        test_set = Subset(test_pool, range(test_count))
        test_loader = DataLoader(
            test_set, batch_size=config["batch_size"], shuffle=False
        )
        test_reference_count = min(reference_count, len(test_pool))
        quality_test_count = min(len(test_pool), config["quality_reference_size"])
        test_features = feature_splits["test"]
        test_holdout_similarity_features = test_features[:test_reference_count]
        quality_test_features = test_features[:quality_test_count]
        test_train_reference = train_reference_features[:test_reference_count]
        test_start = time.perf_counter()
        final_test_metrics = evaluate_checkpoint(
            model, ddpm, test_train_reference,
            test_holdout_similarity_features, quality_test_features, test_loader,
            config, device, selected_update, seed + 500000
        )
        final_test_metrics["reference_feature_seconds"] = 0.0
        final_test_metrics["evaluation_seconds"] = time.perf_counter() - test_start
        final_test_metrics["selected_update"] = selected_update
    result = {
        "schema_version": 3,
        "n_train": n_train,
        "seed": seed,
        "optimizer": config["optimizer"],
        "width": config["width"],
        "learning_rate": config["learning_rate"],
        "dataset": config["dataset"],
        "stop_rule": "pilot_no_stop" if pilot else stop_rule,
        "feature_backend": config["feature_backend"],
        "training_seconds": training_seconds,
        "num_train_updates": update,
        "examples_seen": examples_seen,
        "max_update_budget": max_update,
        "evaluation_seconds_total": (
            sum(row["evaluation_seconds"] for row in rows)
            + (final_test_metrics["evaluation_seconds"] if final_test_metrics else 0.0)
            + visual_audit_seconds
        ),
        "shared_feature_preparation_seconds": reference_feature_seconds,
        "visual_audit_seconds": visual_audit_seconds,
        "visual_audit_path": visual_audit_path,
        "visual_audit_metadata_path": visual_audit_metadata_path,
        "stop_reason": stop_reason,
        "calibration": calibration,
        "selected_update": selected_update,
        "selection_note": selection_note,
        "final_test_metrics": final_test_metrics,
        "rows": rows,
    }
    prefix = "pilot_result" if pilot else "result"
    path = output_dir / (
        f"{prefix}_n{n_train}_seed{seed}_{config['optimizer']}_{stop_rule}.json"
    )
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def calibrate_thresholds(pilot_results, config, output_dir):
    if not pilot_results or any(not result["rows"] for result in pilot_results):
        raise ValueError("Pilot tidak menghasilkan checkpoint untuk kalibrasi")
    baseline_count = min(
        config["pilot_baseline_checkpoints"],
        min(len(result["rows"]) for result in pilot_results)
    )
    baseline = [
        row for result in pilot_results
        for row in result["rows"][:baseline_count]
    ]
    baseline_deltas = [row["delta_f_mem"] for row in baseline]
    baseline_delta = float(np.mean(baseline_deltas))
    baseline_train_rate = float(np.mean([row["f_mem_train"] for row in baseline]))
    seed_uncertainty = float(np.std(baseline_deltas, ddof=1)) if len(baseline_deltas) > 1 else 0.0
    margin = max(config["pilot_delta_margin"], 1.96 * seed_uncertainty)
    pilot_best_fids = [
        min(row["fid"] for row in result["rows"])
        for result in pilot_results
    ]
    quality_target = float(np.mean(pilot_best_fids) + config["pilot_quality_slack"])
    calibration = {
        "source": f"separate_{config['dataset']}_pilot",
        "dataset": config["dataset"],
        "image_size": config["image_size"],
        "channels": config["channels"],
        "feature_size": config["feature_size"],
        "feature_backend": config["feature_backend"],
        "quality_reference_size": config["quality_reference_size"],
        "num_samples_per_seed": config["num_samples_per_seed"],
        "memory_ratio_threshold": config["memory_ratio_threshold"],
        "timesteps": config["timesteps"],
        "ddim_steps": config["ddim_steps"],
        "sampling_seeds": list(config["sampling_seeds"]),
        "pilot_n_train": [result["n_train"] for result in pilot_results],
        "pilot_training_seeds": [result["seed"] for result in pilot_results],
        "pilot_max_update": [result["num_train_updates"] for result in pilot_results],
        "quality_fid_target": float(quality_target),
        "pilot_best_fid_by_training_seed": pilot_best_fids,
        "quality_target_rule": "mean best pilot feature-FID across training seeds + predeclared pilot_quality_slack",
        "pilot_quality_slack": float(config["pilot_quality_slack"]),
        "delta_baseline": baseline_delta,
        "delta_margin": float(margin),
        "delta_limit": float(baseline_delta + margin),
        "train_rate_baseline": baseline_train_rate,
        "train_rate_limit": float(baseline_train_rate + margin),
        "delta_margin_rule": "max(predeclared pilot_delta_margin, 1.96 * mean baseline generation-seed SD)",
        "patience": int(config["patience"]),
        "quality_gain_tolerance": float(config["quality_gain_tolerance"]),
        "baseline_checkpoints": sorted(set(row["update"] for row in baseline)),
        "feature_space": pilot_results[0]["rows"][0]["feature_space"],
    }
    path = output_dir / "pilot_calibration.json"
    path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return calibration


def write_summary(output_dir):
    files = sorted(output_dir.glob("result_*.json"))
    results = []
    for path in files:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("schema_version") == 3:
            results.append(result)
    if not results:
        return
    groups = {}
    for result in results:
        key = (result["n_train"], result["optimizer"], result["stop_rule"])
        groups.setdefault(key, []).append(result)
    summary = []
    for (n, optimizer, stop_rule), runs in sorted(groups.items()):
        test_metrics = [
            run["final_test_metrics"] for run in runs
            if run["final_test_metrics"] is not None
        ]
        aggregate = {}
        for metric in ("fid", "kid", "f_mem_train", "f_mem_holdout", "delta_f_mem"):
            values = [row[metric] for row in test_metrics]
            if values:
                low, high = bootstrap_interval(values, n + len(values))
                aggregate[metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "ci95": [low, high],
                }
        selected = [run["selected_update"] for run in runs]
        saved = [
            run["max_update_budget"] - run["selected_update"]
            for run in runs if run["selected_update"] is not None
        ]
        summary.append({
            "n": n,
            "optimizer": optimizer,
            "stop_rule": stop_rule,
            "training_runs": len(runs),
            "selected_updates": selected,
            "updates_saved_mean": float(np.mean(saved)) if saved else None,
            "evaluation_seconds_total": float(sum(
                run["evaluation_seconds_total"] for run in runs
            )),
            "training_seconds_total": float(sum(run["training_seconds"] for run in runs)),
            "stop_reasons": [run["stop_reason"] for run in runs],
            "test_metrics_across_training_runs": aggregate,
            "calibration": runs[0]["calibration"],
        })
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def load_config(path):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quality-constrained DDPM early stopping with train/holdout monitoring"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", choices=["synthetic", "celeba"], default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default=None)
    parser.add_argument("--optimizers", nargs="+", choices=["adam", "sgd"], default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-n", type=int, default=None)
    parser.add_argument("--max-update", type=int, default=None)
    parser.add_argument("--ddim-steps", type=int, default=None)
    parser.add_argument("--num-samples-per-seed", type=int, default=None)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--calibration", default=None,
                        help="Kalibrasi pilot JSON untuk stopping pada run utama")
    parser.add_argument(
                        "--stop-rule",
                        choices=["combined", "quality", "loss", "no-holdout", "no-patience", "none"],
                        default=None)
    parser.add_argument(
        "--stop-rules", nargs="+",
        choices=["combined", "quality", "loss", "no-holdout", "no-patience", "none"],
        default=None
    )
    parser.add_argument("--feature-backend", choices=["inception", "pooled_pixels"],
                        default=None)
    parser.add_argument("--output", default="outputs")
    return parser.parse_args()


def finalize_config(config):
    required = (
        "seed", "device", "dataset", "image_size", "batch_size", "channels",
        "train_sizes", "num_val", "num_test", "width", "optimizer",
        "learning_rate", "weight_decay", "timesteps", "ddim_steps",
        "checkpoints", "memory_ratio_threshold"
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Konfigurasi kehilangan kunci: " + ", ".join(missing))
    config.setdefault("feature_backend", "inception")
    config.setdefault("feature_batch_size", 16)
    config.setdefault("feature_size", 8)
    config.setdefault("reference_pool_size", 1024)
    config.setdefault("quality_reference_size", 1024)
    config.setdefault("validation_samples", 256)
    config.setdefault("sampling_seeds", list(range(7101, 7109)))
    config.setdefault("num_samples_per_seed", 128)
    config.setdefault("validation_timesteps", [
        1, max(1, config["timesteps"] // 4),
        max(1, config["timesteps"] // 2), config["timesteps"] - 1
    ])
    config.setdefault("validation_noise_seed", config["seed"] + 900000)
    config.setdefault("pilot_train_size", min(config["train_sizes"]))
    config.setdefault("pilot_training_seeds", [
        config["seed"] + 10000 + i for i in range(3)
    ])
    config.setdefault("pilot_baseline_checkpoints", 2)
    config.setdefault("pilot_quality_slack", 0.1)
    config.setdefault("pilot_delta_margin", 0.05)
    config.setdefault("patience", 2)
    config.setdefault("quality_gain_tolerance", 0.01)
    config.setdefault("audit_samples_per_seed", 16)
    config.setdefault("audit_max_pairs", 12)
    if len(config["sampling_seeds"]) < 2:
        raise ValueError("sampling_seeds harus berisi sedikitnya dua seed generasi")
    if config["num_samples_per_seed"] < 2:
        raise ValueError("num_samples_per_seed harus sedikitnya dua")
    if config["reference_pool_size"] < 2:
        raise ValueError("reference_pool_size harus sedikitnya dua")
    if config["quality_reference_size"] < 2:
        raise ValueError("quality_reference_size harus sedikitnya dua")
    if config["feature_backend"] not in ("inception", "pooled_pixels"):
        raise ValueError("feature_backend harus inception atau pooled_pixels")
    if config["image_size"] < 1:
        raise ValueError("image_size harus positif")
    if config["channels"] < 1:
        raise ValueError("channels harus positif")
    if config["batch_size"] < 1:
        raise ValueError("batch_size harus positif")
    if config["width"] < 1:
        raise ValueError("width harus positif")
    if config["timesteps"] < 1:
        raise ValueError("timesteps harus positif")
    if config["ddim_steps"] < 1:
        raise ValueError("ddim_steps harus positif")
    if config["feature_batch_size"] < 1:
        raise ValueError("feature_batch_size harus positif")
    if config["audit_samples_per_seed"] < 1 or config["audit_max_pairs"] < 1:
        raise ValueError("Batas audit visual harus positif")
    if not config["checkpoints"] or any(step <= 0 for step in config["checkpoints"]):
        raise ValueError("checkpoints harus berisi update positif")
    if any(step >= config["timesteps"] for step in config["validation_timesteps"]):
        raise ValueError("Setiap validation_timestep harus berada dalam [0, timesteps)")
    return config


def main():
    args = parse_args()
    config = finalize_config(load_config(args.config))
    if args.dataset:
        config["dataset"] = args.dataset
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.optimizer:
        config["optimizer"] = args.optimizer
    if args.width:
        config["width"] = args.width
    if args.learning_rate:
        config["learning_rate"] = args.learning_rate
    if args.ddim_steps:
        config["ddim_steps"] = args.ddim_steps
    if args.num_samples_per_seed:
        config["num_samples_per_seed"] = args.num_samples_per_seed
    if args.feature_backend:
        config["feature_backend"] = args.feature_backend
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.max_update is not None:
        config["checkpoints"] = [
            step for step in config["checkpoints"] if step <= args.max_update
        ]
        if not config["checkpoints"]:
            raise ValueError("--max-update harus mencapai checkpoint pertama")
    if args.max_n:
        config["train_sizes"] = [n for n in config["train_sizes"] if n <= args.max_n]
    if not config["train_sizes"]:
        raise ValueError("Tidak ada train size yang tersisa setelah filter")

    if args.pilot_only:
        pilot_size = min(config["pilot_train_size"], max(config["train_sizes"]))
        pilot_seeds = config["pilot_training_seeds"]
        gmm_smoke = run_gaussian_2d_smoke(config, output_dir, pilot_seeds[0])
        pilot_results = []
        for pilot_seed in pilot_seeds:
            train_pool, val_pool, test_pool = prepare_splits(
                config, pilot_size, pilot_seed
            )
            feature_splits = prepare_feature_splits(
                train_pool, val_pool, test_pool, config,
                make_device(config["device"])
            )
            pilot_results.append(train_one(
                config, pilot_size, pilot_seed, output_dir,
                train_pool, val_pool, test_pool, feature_splits,
                calibration=None, pilot=True, stop_rule="none"
            ))
        calibration = calibrate_thresholds(pilot_results, config, output_dir)
        print("Gaussian 2D smoke test:")
        print(json.dumps(gmm_smoke["means"], indent=2))
        print(json.dumps(calibration, indent=2))
        return

    calibration_path = Path(args.calibration) if args.calibration else (
        output_dir / "pilot_calibration.json"
    )
    calibration = None
    optimizers = args.optimizers or (
        [args.optimizer] if args.optimizer else config.get(
            "optimizers", [config["optimizer"]]
        )
    )
    stop_rules = args.stop_rules or (
        [args.stop_rule] if args.stop_rule else config.get("stop_rules", ["combined"])
    )
    if any(rule != "none" for rule in stop_rules):
        if not calibration_path.exists():
            raise FileNotFoundError(
                f"Kalibrasi pilot tidak ditemukan: {calibration_path}. "
                "Jalankan --pilot-only terlebih dahulu atau berikan --calibration."
            )
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        compatibility = {
            "dataset": config["dataset"],
            "image_size": config["image_size"],
            "channels": config["channels"],
            "feature_size": config["feature_size"],
            "feature_backend": config["feature_backend"],
            "quality_reference_size": config["quality_reference_size"],
            "num_samples_per_seed": config["num_samples_per_seed"],
            "memory_ratio_threshold": config["memory_ratio_threshold"],
            "timesteps": config["timesteps"],
            "ddim_steps": config["ddim_steps"],
            "sampling_seeds": list(config["sampling_seeds"]),
        }
        mismatches = [
            key for key, value in compatibility.items()
            if calibration.get(key) != value
        ]
        if mismatches:
            raise ValueError(
                "Kalibrasi pilot tidak cocok pada: " + ", ".join(mismatches)
                + ". Jalankan pilot terpisah dengan dataset dan pengaturan evaluasi yang sama."
            )

    effective_config = dict(config)
    effective_config["optimizers"] = optimizers
    effective_config["stop_rules"] = stop_rules
    effective_config["training_seeds"] = [
        config["seed"] + i for i in range(args.seeds)
    ]
    (output_dir / "effective_config.json").write_text(
        json.dumps(effective_config, indent=2), encoding="utf-8"
    )

    experiment_start = time.perf_counter()
    experiment_runs = []
    feature_preparation_seconds = 0.0
    for seed_offset in range(args.seeds):
        actual_seed = config["seed"] + seed_offset
        train_pool, val_pool, test_pool = prepare_splits(
            config, max(config["train_sizes"]), actual_seed
        )
        feature_splits = prepare_feature_splits(
            train_pool, val_pool, test_pool, config, make_device(config["device"])
        )
        feature_preparation_seconds += feature_splits["prep_seconds"]
        for optimizer_name in optimizers:
            run_config = dict(config)
            run_config["optimizer"] = optimizer_name
            for stop_rule in stop_rules:
                for n in config["train_sizes"]:
                    experiment_runs.append(train_one(
                        run_config, n, actual_seed, output_dir,
                        train_pool, val_pool, test_pool, feature_splits,
                        calibration=calibration, pilot=False, stop_rule=stop_rule
                    ))
    write_summary(output_dir)
    experiment_summary = {
        "dataset": config["dataset"],
        "train_sizes": config["train_sizes"],
        "training_seeds": [
            config["seed"] + i for i in range(args.seeds)
        ],
        "optimizers": optimizers,
        "stop_rules": stop_rules,
        "feature_backend": config["feature_backend"],
        "feature_space": feature_space_name(config),
        "shared_feature_preparation_seconds": feature_preparation_seconds,
        "checkpoint_and_test_evaluation_seconds": float(sum(
            run["evaluation_seconds_total"] for run in experiment_runs
        )),
        "total_evaluation_seconds": feature_preparation_seconds + float(sum(
            run["evaluation_seconds_total"] for run in experiment_runs
        )),
        "total_training_seconds": float(sum(
            run["training_seconds"] for run in experiment_runs
        )),
        "total_updates_saved": int(sum(
            max(0, run["max_update_budget"] - run["selected_update"])
            for run in experiment_runs if run["selected_update"] is not None
        )),
        "wall_seconds": time.perf_counter() - experiment_start,
        "runs": len(experiment_runs),
        "calibration": calibration,
        "learning_rate_by_optimizer": {
            run["optimizer"]: run["learning_rate"] for run in experiment_runs
        },
        "note": "Final test metrics are computed only after each rule selects a checkpoint.",
    }
    (output_dir / "experiment_summary.json").write_text(
        json.dumps(experiment_summary, indent=2), encoding="utf-8"
    )
    print(f"Done. Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
