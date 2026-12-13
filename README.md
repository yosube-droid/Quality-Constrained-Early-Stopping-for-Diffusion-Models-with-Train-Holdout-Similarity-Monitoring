# Quality-Constrained Early Stopping for Diffusion Models with Train–Holdout Similarity Monitoring

## Generalisasi dan Memorization

## Implementasi eksekusi dari `Project_Tahap_1_Kajian_Utama.pdf`.

## Instalasi

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Uji cepat sintetis

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --dataset synthetic --seeds 1 --max-n 512 --output outputs/synthetic
```

## Dataset citra

Tempatkan citra CelebA atau folder citra yang dapat dibaca `torchvision.ImageFolder` pada `data/celeba`, lalu jalankan:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --dataset celeba --data-dir data/celeba --seeds 3 --output outputs/celeba
```

Program menyimpan checkpoint, metrik validasi, status risiko, dan ringkasan ke direktori output. Citra CelebA dipakai untuk memastikan pipeline.
