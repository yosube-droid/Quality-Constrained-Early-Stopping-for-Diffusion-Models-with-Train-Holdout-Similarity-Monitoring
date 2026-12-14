# Project Tahap 2

## Quality-constrained early stopping

The training script monitors sample quality and the difference between extreme-nearest-neighbor rates against equally sized training and holdout pools. The same generation seeds are reused at every checkpoint. A separate pilot sets the quality target and train-holdout margin; the main run applies patience to a persistent similarity increase together with a quality plateau.

## Pilot and main run

Run the pilot first. It trains the configured pilot subset without early stopping and writes `pilot_calibration.json`:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --pilot-only --output outputs\pilot
```

Run the main experiment using that calibration:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --calibration outputs\pilot\pilot_calibration.json --seeds 3 --output outputs\main
```

For a fixed-budget baseline without early stopping:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --stop-rule none --seeds 3 --output outputs\fixed_budget
```

Available stopping rules are `combined`, `quality`, `loss`, `no-holdout`, `no-patience`, and `none`. The combined rule is the primary method; the others support the requested baselines and ablations. `--max-update`, `--max-n`, and `--num-samples-per-seed` can limit pilot runs, but use the same evaluation settings when comparing methods.

## Dataset

The default dataset is a synthetic three-component Gaussian image dataset. For real images, place CelebA under `data/celeba` or use an `ImageFolder` directory and run:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --dataset celeba --data-dir data\celeba --calibration outputs\pilot\pilot_calibration.json --seeds 3 --output outputs\celeba
```

The script writes per-run JSON, checkpoint files containing model/optimizer state and metadata, a summary, and final test metrics for the selected checkpoint. The current lightweight feature representation is adaptive average-pooled image pixels; its Fréchet and polynomial-kernel scores are not standard Inception FID/KID and must be reported as such.

Calibrate separately for each dataset/preprocessing/feature configuration. A synthetic pilot calibration must not be reused for CelebA. For CelebA, run a matching pilot first:

```powershell
.\.venv\Scripts\python.exe diffusion_project.py --dataset celeba --data-dir data\celeba --pilot-only --output outputs\celeba_pilot
.\.venv\Scripts\python.exe diffusion_project.py --dataset celeba --data-dir data\celeba --calibration outputs\celeba_pilot\pilot_calibration.json --seeds 3 --output outputs\celeba
```
