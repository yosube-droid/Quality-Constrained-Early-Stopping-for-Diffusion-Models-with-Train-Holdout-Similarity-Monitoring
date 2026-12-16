import argparse
import copy
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import CelebA, ImageFolder
from torchvision.models import inception_v3, Inception_V3_Weights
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
        self.images = torch.stack([
            torch.exp(-((torch.linspace(-4, 4, size)[:, None] - p[0]) ** 2
                        + (torch.linspace(-4, 4, size)[None, :] - p[1]) ** 2) / 0.8)
            for p in points
        ]).unsqueeze(1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], torch.tensor(0)


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=time.device) * -(math.log(10000.0) / (half - 1))
        )
        args = time[:, None].float() * freqs[None]
        return torch.cat((args.sin(), args.cos()), dim=-1)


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
    def ddim_sample(self, model, n, channels=1, size=32, steps=50):
        model.eval()
        x = torch.randn(n, channels, size, size, device=self.device)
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


def load_image_dataset(data_dir, size, n_train, n_val, n_test, seed, channels=1):
    if channels == 1:
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
    elif channels == 3:
        transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    else:
        raise ValueError("channels must be 1 or 3")
    root = Path(data_dir)
    if any(root.glob("batches/*/*.jpg")):
        dataset = ImageFolder(str(root / "batches"), transform=transform)
    elif any(root.glob("*/*.jpg")):
        dataset = ImageFolder(str(root), transform=transform)
    elif (root / "celeba").exists():
        dataset = CelebA(str(root), split="train", download=False, transform=transform)
    elif not root.exists() or not any(root.iterdir()):
        root.mkdir(parents=True, exist_ok=True)
        dataset = CelebA(str(root), split="train", download=True, transform=transform)
    elif any(root.glob("*/*.jpg")) or any(root.glob("*/*.png")):
        dataset = ImageFolder(str(root), transform=transform)
    elif root.exists() and any(root.glob("*.jpg")):
        from PIL import Image
        class FolderListDataset(Dataset):
            def __init__(self, files, transform):
                self.files = files
                self.transform = transform
            def __len__(self):
                return len(self.files)
            def __getitem__(self, idx):
                return self.transform(Image.open(self.files[idx]).convert("RGB" if channels == 3 else "L")), torch.tensor(0)
        files = sorted([*root.glob("*.jpg"), *root.glob("*.jpeg"), *root.glob("*.png")])
        dataset = FolderListDataset(files, transform)
    else:
        raise FileNotFoundError(
            f"CelebA/ImageFolder not found at {root}. Use --dataset synthetic or --data-dir."
        )
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(dataset), generator=g).tolist()
    needed = n_train + n_val + n_test
    if len(dataset) < needed:
        raise ValueError(f"Dataset only has {len(dataset)} images; {needed} required")
    train = perm[:n_train]
    val = perm[n_train:n_train + n_val]
    test = perm[n_train + n_val:needed]
    return (Subset(dataset, train), Subset(dataset, val),
            Subset(dataset, test), n_train)


def flatten_images(images):
    return images.reshape(images.shape[0], -1).cpu().numpy()


def nnd_ratio(samples, references, ratio_threshold=0.333333):
    from sklearn.neighbors import NearestNeighbors
    samples = flatten_images((samples + 1) / 2)
    references = flatten_images((references + 1) / 2)
    nn = NearestNeighbors(n_neighbors=min(2, len(references))).fit(references)
    distances, _ = nn.kneighbors(samples)
    if distances.shape[1] < 2:
        return 0.0, 0.0
    ratios = distances[:, 0] / np.maximum(distances[:, 1], 1e-12)
    fraction = float(np.mean(ratios <= ratio_threshold))
    return fraction, float(np.mean(ratios))


def frechet_statistics(samples, references):
    samples = flatten_images((samples + 1) / 2)
    references = flatten_images((references + 1) / 2)
    mu1, mu2 = samples.mean(0), references.mean(0)
    cov1 = np.cov(samples, rowvar=False) + np.eye(samples.shape[1]) * 1e-6
    cov2 = np.cov(references, rowvar=False) + np.eye(samples.shape[1]) * 1e-6
    covmean = cov_root(cov1 @ cov2)
    fid = float(np.sum((mu1 - mu2) ** 2) + np.trace(cov1 + cov2 - 2 * covmean))
    return fid


def kernel_inception_distance(samples, references, degree=3, gamma=None, coef=1.0):
    samples = flatten_images((samples + 1) / 2)
    references = flatten_images((references + 1) / 2)
    if gamma is None:
        gamma = 1.0 / samples.shape[1]

    def kernel(a, b):
        gram = gamma * (a @ b.T)
        return (gram + coef) ** degree

    xx = kernel(samples, samples).mean()
    yy = kernel(references, references).mean()
    xy = kernel(samples, references).mean()
    return float(max(xx + yy - 2 * xy, 0.0))


def cov_root(cov):
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


@torch.no_grad()
def inception_features(images, device):
    model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
    model.fc = nn.Identity()
    model.eval()
    model.to(device)
    images = F.interpolate((images + 1) / 2, size=(299, 299), mode="bilinear")
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    features = []
    for start in range(0, len(images), 16):
        features.append(model(images[start:start + 16].to(device)).cpu())
    return torch.cat(features)


def evaluate_checkpoint(model, ddpm, train_loader, val_loader, channels, size,
                        num_samples, ddim_steps, device, use_inception=True):
    samples = ddpm.ddim_sample(model, num_samples, channels, size, ddim_steps).cpu()
    train_images = torch.cat([batch[0] for batch in train_loader], dim=0)[:2048]
    val_images = torch.cat([batch[0] for batch in val_loader], dim=0)[:2048]
    if use_inception and channels == 1:
        use_inception = False
    if use_inception:
        s = inception_features(samples, device).numpy()
        v = inception_features(val_images, device).numpy()
        mu1, mu2 = s.mean(0), v.mean(0)
        cov1 = np.cov(s, rowvar=False)
        cov2 = np.cov(v, rowvar=False)
        covmean = cov_root(cov1 @ cov2)
        fid = float(np.sum((mu1 - mu2) ** 2) + np.trace(cov1 + cov2 - 2 * covmean))
    else:
        fid = frechet_statistics(samples, val_images)
    kid = kernel_inception_distance(samples, val_images)
    mem_fraction, mean_ratio = nnd_ratio(samples, train_images)
    model.eval()
    val_loss = 0.0
    val_count = 0
    with torch.no_grad():
        for images, _ in val_loader:
            images = images.to(device)
            t = torch.ones(images.shape[0], dtype=torch.long, device=device)
            noise = torch.randn_like(images)
            noisy = ddpm.q_sample(images, t, noise)
            val_loss += F.mse_loss(model(noisy, t), noise).item() * images.shape[0]
            val_count += images.shape[0]
    return {"fid": fid, "kid": kid, "val_loss": val_loss / max(val_count, 1),
            "f_mem": mem_fraction, "mean_nndr": mean_ratio}


def set_risk(metrics, fid_threshold, fid_tolerance, mem_fraction_threshold):
    if metrics["fid"] > fid_threshold + fid_tolerance:
        return "red"
    if metrics["f_mem"] >= mem_fraction_threshold:
        return "red"
    if metrics["fid"] > fid_threshold or metrics["f_mem"] > mem_fraction_threshold * 0.5:
        return "yellow"
    return "green"


def train_one(config, n_train, seed, output_dir):
    seed_everything(seed)
    device = make_device(config["device"])
    if config["dataset"] == "synthetic":
        dataset_size = n_train + config["num_val"] + config["num_test"]
        dataset = SyntheticDataset(dataset_size, config["image_size"], seed)
        train_set = Subset(dataset, range(n_train))
        val_set = Subset(dataset, range(n_train, n_train + config["num_val"]))
    else:
        train_set, val_set, test_set, n_train = load_image_dataset(
            config["data_dir"], config["image_size"], n_train,
            config["num_val"], config["num_test"], seed, config["channels"]
        )
    train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])
    model = SmallUNet(config["channels"], config["width"]).to(device)
    ddpm = DDPM(config["timesteps"], device)
    if config["optimizer"].lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                    momentum=0.9, weight_decay=config["weight_decay"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                     weight_decay=config["weight_decay"])
    max_update = max(config["checkpoints"])
    rows = []
    generated = 0
    model.train()
    pbar = tqdm(total=max_update, desc=f"n={n_train} seed={seed}")
    update = 0
    while update < max_update:
        for images, _ in train_loader:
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
            generated += images.shape[0]
            pbar.update(1)
            if update in config["checkpoints"]:
                metrics = evaluate_checkpoint(
                    model, ddpm, train_loader, val_loader, config["channels"],
                    config["image_size"], min(config["num_samples"], 256),
                    config["ddim_steps"], device, use_inception=False
                )
                risk = set_risk(metrics, config["fid_threshold"],
                                config["fid_tolerance"],
                                config["memory_fraction_threshold"])
                row = {"update": update, "examples_seen": generated,
                       "train_loss": float(loss.item()), **metrics, "risk": risk}
                rows.append(row)
                (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(),
                           output_dir / "checkpoints" / f"{seed}_{update}.pt")
                if risk == "red":
                    break
        if rows and rows[-1]["risk"] == "red":
            break
    pbar.close()
    result = {
        "n_train": n_train, "seed": seed, "optimizer": config["optimizer"],
        "width": config["width"], "learning_rate": config["learning_rate"],
        "rows": rows
    }
    with open(output_dir / f"result_n{n_train}_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def write_summary(output_dir):
    files = sorted(output_dir.glob("result_*.json"))
    results = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not results:
        return
    groups = {}
    for result in results:
        groups.setdefault(result["n_train"], []).append(result)
    summary = []
    for n, runs in sorted(groups.items()):
        tau_gen = []
        tau_mem = []
        for run in runs:
            gen = next((r["update"] for r in run["rows"] if r["fid"] <= run.get("fid_threshold", 100.0)), None)
            mem = next((r["update"] for r in run["rows"] if r["f_mem"] >= 0.05), None)
            if gen is not None:
                tau_gen.append(gen)
            if mem is not None:
                tau_mem.append(mem)
        summary.append({
            "n": n,
            "runs": len(runs),
            "tau_gen_median": float(np.median(tau_gen)) if tau_gen else None,
            "tau_mem_median": float(np.median(tau_mem)) if tau_mem else None,
        })
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def load_config(path):
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="DDPM memorization early-stopping experiment")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", choices=["synthetic", "celeba"], default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--max-n", type=int, default=None)
    parser.add_argument("--output", default="outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.dataset:
        config["dataset"] = args.dataset
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.optimizer:
        config["optimizer"] = args.optimizer
    if args.width:
        config["width"] = args.width
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.max_n:
        config["train_sizes"] = [n for n in config["train_sizes"] if n <= args.max_n]
    for n in config["train_sizes"]:
        for seed in range(args.seeds):
            actual_seed = config["seed"] + seed
            train_one(config, n, actual_seed, output_dir)
    write_summary(output_dir)
    print(f"Done. Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
