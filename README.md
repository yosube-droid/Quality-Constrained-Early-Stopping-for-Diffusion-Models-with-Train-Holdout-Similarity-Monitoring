# Project Tahap 2
## Judul yang sarankan:
# "Quality-Constrained Early Stopping for Diffusion Models with Train–Holdout Similarity Monitoring"

# Implementasi eksekusi dari "Project Tahap 1".

## Instalasi

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Uji cepat sintetis

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --dataset synthetic --seeds 1 --max-n 512 --output outputs/synthetic
```

## Dataset citra

Tempatkan citra CelebA atau folder citra yang dapat dibaca `torchvision.ImageFolder` pada `Data/CelebA/batches
`, lalu jalankan:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --dataset celeba --data-dir data/celeba --seeds 3 --output outputs/celeba
```

Program menyimpan checkpoint, metrik validasi, status risiko, dan ringkasan ke direktori output. Citra CelebA dipakai untuk memastikan pipeline.

Untuk evaluasi sintetis pada checkpoint hingga 1.000 update, sambil tetap mencatat metrik setelah status risiko merah:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --dataset synthetic --seeds 1 --max-update 1000 --continue-after-red --output outputs\fid_corrected
```

FID dihitung dengan rumus Fréchet pada fitur piksel untuk data sintetis grayscale; nilainya tidak setara dengan FID berbasis fitur Inception. Opsi `--continue-after-red` meneruskan evaluasi melewati status merah, sedangkan `--max-update` membatasi checkpoint yang dijalankan.
