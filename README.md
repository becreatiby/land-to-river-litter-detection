# Land-to-river litter detection

Code and result tables for the manuscript **"Can Land-Trained Litter Detectors Monitor Rivers? Accuracy Loss and Lightweight Model Selection"** (Abi, Puspitasari, Sumanto; manuscript in preparation).

Single-class litter detectors are usually trained on public land photographs, while river images with labels are scarce. This study measures how much accuracy a land-trained detector loses on rivers, with confidence intervals over test images, video clips and repeated training runs, and selects a lightweight detector by an explicit rule.

## What was done

- **Training data:** TACO, optionally combined with PlastOPol (one-class version). All annotations are mapped to a single class, `litter`.
- **Test data:** TACO test split (land) and the Indonesia subset of FloatWaste (rivers, Citarum basin): 862 frames from 320 video clips at 9 sites. No fine-tuning on river images.
- **Stage 1:** seven detectors screened on TACO (YOLOv8s, YOLO11n/s, YOLO26n/s, RT-DETR-L, RF-DETR-small), 40 epochs, 640 px.
- **Stage 2:** three finalists (YOLOv8s, YOLO26s, RT-DETR-L), each trained on TACO and on TACO + PlastOPol, seeds 0-2 (18 runs).
- **Metrics:** COCO AP50:95 (also AP50 and size-stratified AP). Bootstrap with 1,000 resamples over images; a two-level bootstrap over images and seeds; a cluster bootstrap by video clip for FloatWaste-Indonesia.

## Main result (3-seed mean AP50:95, TACO + PlastOPol models)

| Model | TACO | River | Relative drop |
|---|---|---|---|
| YOLO26s | 0.421 | 0.140 | 66.9% |
| RT-DETR-L | 0.453 | 0.140 | 69.1% |
| YOLOv8s | 0.402 | 0.113 | 71.9% |

All six configurations lost 67% to 72%. YOLO26s versus RT-DETR-L on the river: difference 0.000 (95% CI -0.020 to 0.028). CPU latency per image: YOLOv8s 81 ms, YOLO26s 85 ms, RT-DETR-L 415 ms. Full tables are in `results/`.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/full_experiment_log.ipynb` | The Colab notebook used for the experiments, with outputs removed. It is an exploratory log and includes dead ends and re-runs, in particular the RF-DETR attempts. |
| `scripts/` | Standalone scripts for the later stages (see below). |
| `results/` | CSV result tables behind the manuscript. |
| `requirements.txt` | Versions used for the reported runs. |

### Notebook map (cell numbers, 0-based)

| Cells | Purpose |
|---|---|
| 0-3, 51, 54-56 | Google Drive authentication and mounting, GPU check |
| 4-7 | Package installation; download of TACO, PlastOPol and FloatWaste |
| 8-18 | Dataset audits, conversion to YOLO format, YAML files, leakage and count checks |
| 19-39 | Stage 1 screening and RF-DETR attempts |
| 40-47 | Stage 2 training, prediction (seed 0) and first metrics |
| 48-53 | Configuration audits and seed runs |

### Scripts

| Script | Purpose |
|---|---|
| `train_extra_seeds.py` | Training and evaluation of seeds 1 and 2 |
| `stats_bootstrap_main.py` | Main statistics: point estimates, bootstrap CIs, paired differences, two-level bootstrap |
| `seed_ap50_and_scene_sensitivity.py` | AP50 per seed and a sensitivity analysis on scene subsets |
| `convergence_and_latency.py` | Convergence of every run and CPU latency |
| `pr_curves_and_error_counts.py` | Precision-recall curves and TP/FP/FN counts at a fixed threshold |
| `stats_v5.py` | Later statistics revision, including per-clip and per-site counts for FloatWaste |

## Data

Datasets are **not** included. Download them from their original sources and respect each licence:

- TACO: <https://github.com/pedropro/TACO>
- PlastOPol (one-class): <https://zenodo.org/records/5829156>
- FloatWaste: <https://huggingface.co/datasets/OliviaWuYJ/sc-floatwaste>, folder `images/Indonesia` and the `annotations` files. The Indonesia subset is released under CC BY 4.0.

## Reproducing

The scripts were written for Google Colab and contain **hard-coded Colab/Drive paths** (for example `/content/drive/MyDrive/litter_paper`). Edit these before running elsewhere. A GPU is required for training; the statistics scripts only need the prediction JSON files and ground-truth COCO files.

```bash
pip install -r requirements.txt
```

## Limitations of this release

- Prediction JSON files, trained weights and run folders are not included because of size.
- Outputs of the later analysis scripts (`stats_v5.py`, `pr_curves_and_error_counts.py`) are not included; run the scripts to regenerate them.
- RT-DETR-L had not converged at 40 epochs (validation mAP was still rising); its numbers should be read with that in mind.
- The scripts were developed incrementally in a notebook, so they are not a single one-command pipeline.

## Licence

Code: MIT (see `LICENSE`). Datasets keep their own licences.

## Notes on `results/convergence_latency/convergence.csv`

Validation mAP50:95 (TACO val) per run, taken from each run's `results.csv`: the last value, the range over the last five epochs, the gain over the last ten epochs, and the best epoch. It covers the 20 completed 40-epoch runs (stage 1 screening, stage 2 seed 0, and seeds 1-2). It leaves out three folders on purpose: two copies of stage-2 runs in `_backup_before_seeds`, one run that was stopped at epoch 3 (`yolo26s_taco_seed1`), and the 80-epoch RT-DETR-L run, which is reported separately. The YOLO26s seed-0 run with PlastOPol has no `results.csv` on disk, so its convergence is not in this table. An earlier version of this file was empty by mistake and has been regenerated.
