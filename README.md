# DDPM Quality-Constrained Early Stopping

Program `diffusion_project.py` melatih DDPM untuk menghasilkan citra sintetis 32x32, mengevaluasi mutu pada setiap checkpoint, dan memantau kemiripan sampel terhadap pool training dan holdout.

## Konfigurasi Aktif

Konfigurasi saat ini menggunakan dataset CelebA batch yang dibaca langsung dari folder:

```text
Data/CelebA/batches/batch_000
```

Isi `batch_000` adalah 1.000 file `.jpg`. Loader mendukung:

- Gambar langsung di dalam satu folder.
- Gambar di dalam subfolder batch.
- Ekstensi `.jpg`, `.jpeg`, `.png`, `.bmp`, dan `.webp`.
- `ImageFolder` lama dan struktur CelebA bawaan jika tersedia.

Konfigurasi aktif pada `config.yaml`:

```yaml
seed: 42
device: auto
dataset: celeba
data_dir: Data/CelebA/batches/batch_000
image_size: 32
batch_size: 32
channels: 1
train_sizes: [128]
num_val: 256
num_test: 256
validation_samples: 256
quality_reference_size: 256
reference_pool_size: 256
timesteps: 200
ddim_steps: 50
num_samples_per_seed: 128
checkpoints: [100, 500, 1000, 2000, 5000, 10000]
feature_backend: inception
```

Total data yang dipilih adalah 128 training + 256 validation + 256 test = 640 citra. Dengan 1.000 citra pada batch tersebut, konfigurasi ini memiliki batas data yang cukup.

## Instalasi

Gunakan virtual environment proyek:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install torch torchvision tqdm numpy scikit-learn matplotlib pillow pyyaml python-pptx python-docx pypdf
```

## Pilot dan Kalibrasi

Sebelum run utama, jalankan pilot terpisah menggunakan tiga seed training. Output kalibrasi ditulis ke `outputs/pilot_calibration.json`:

```powershell
& ".\.venv\Scripts\python.exe" diffusion_project.py --pilot-only --config config.yaml --output outputs
```

Pilot menghasilkan:

- Sumber kalibrasi: `separate_celeba_pilot`
- FID target: sekitar `198.6420`
- Delta limit: `0.05`
- Train-rate limit: `0.05`
- Patience: `2`

Kalibrasi tidak boleh dipindah lintas dataset atau lintas preprocessing/feature-space yang berbeda.

## Run Utama

Untuk satu seed utama dan perbandingan metode combined/fixed-budget:

```powershell
& ".\.venv\Scripts\python.exe" diffusion_project.py --config config.yaml --output outputs --seeds 1 --optimizers adam --stop-rules combined none
```

Aturan yang tersedia:

```text
combined     kualitas FID + kemiripan Delta + patience
quality      target kualitas
loss         validation denoising loss terendah
no-holdout   tidak memakai holdout dalam trigger
no-patience  pelanggaran tanpa patience
none         fixed budget sampai update terakhir
```

## Hasil Run Terbaru

Run aktual menggunakan:

- Dataset: `batch_000`
- Training: 128 citra
- Validation: 256 citra
- Test: 256 citra
- Seed training: 42
- Optimizer: Adam
- Update: 10.000
- Seed generasi: 7101–7108

Hasil test akhir:

| Metrik | Combined | Fixed-budget |
|---|---:|---:|
| FID pooled | 185.5204 | 185.5204 |
| KID pooled | 0.1631616 | 0.1631616 |
| Validation loss | 0.2919794 | 0.2919794 |
| F-Mem Train | 0.0 | 0.0 |
| F-Mem Holdout | 0.0 | 0.0 |
| Delta F-Mem | 0.0 | 0.0 |
| Selected update | 10.000 | 10.000 |
| Update saved | 0 | 0 |

Pada checkpoint 100, FID pooled adalah 335.3094 dan turun menjadi 185.5204 pada checkpoint 10.000.

## Struktur Output

```text
outputs/
├── pilot_calibration.json
├── pilot_result_n128_seed10042_adam_none.json
├── pilot_result_n128_seed10043_adam_none.json
├── pilot_result_n128_seed10044_adam_none.json
├── result_n128_seed42_adam_combined.json
├── result_n128_seed42_adam_none.json
├── summary.json
├── experiment_summary.json
├── effective_config.json
├── gmm_2d_smoke.json
├── checkpoints/
└── visual_audit/
```

Setiap run JSON mencatat:

- Waktu training dan evaluasi.
- Bobot model yang dipilih.
- FID dan KID pooled.
- Statistik antar seed generasi.
- F-Mem Train, F-Mem Holdout, dan Delta F-Mem.
- Validation loss.
- Alasan berhenti dan checkpoint terpilih.
- Lokasi audit visual.

## Metrik

- **FID**: jarak distribusi fitur citra sintetis terhadap pool referensi; semakin kecil semakin baik.
- **KID**: polynomial MMD; semakin kecil semakin baik.
- **Val loss**: MSE prediksi noise; semakin kecil umumnya menunjukkan denoising lebih baik.
- **NNDR**: jarak tetangga terdekat dibagi jarak tetangga kedua.
- **F-Mem**: proporsi sampel yang memenuhi threshold NNDR ekstrem.
- **Delta F-Mem**: F-Mem Train dikurangi F-Mem Holdout.

Nilai F-Mem nol pada run ini bukan bukti absolut tidak ada memorisasi. Interpretasi terbatas oleh ukuran pool, jumlah seed training, resolusi 32x32, fitur, dan threshold.

## Pembacaan Dataset yang Langsung

Contoh menggunakan satu batch:

```powershell
& ".\.venv\Scripts\python.exe" diffusion_project.py --dataset celeba --data-dir "Data/CelebA/batches/batch_000" --config config.yaml --pilot-only --output outputs
```

Contoh menggunakan seluruh pohon batch:

```powershell
& ".\.venv\Scripts\python.exe" diffusion_project.py --dataset celeba --data-dir "Data/CelebA/batches" --config config.yaml --pilot-only --output outputs
```

## Penggunaan Dataset Sintetis

Untuk kembali menggunakan data Gaussian sintetis:

```yaml
dataset: synthetic
data_dir:
```

Atau melalui argumen:

```powershell
& ".\.venv\Scripts\python.exe" diffusion_project.py --dataset synthetic --config config.yaml --output outputs
```
