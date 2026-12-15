# Land-to-river litter detection

Code and result tables for the manuscript **"Can Land-Trained Litter Detectors Monitor Rivers? Accuracy Loss and Lightweight Model Selection"** (Abi, Puspitasari, Sumanto; manuscript in preparation).

**Data archive (predictions, trained weights, split lists, scene-subset labels and key): <https://doi.org/10.5281/zenodo.25254085>** (CC BY 4.0). This repository holds the code and result tables.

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

All six configurations lost 67% to 72%. YOLO26s versus RT-DETR-L on the river (3 seeds): difference 0.000 (95% CI -0.020 to 0.028). Five seeds for the three TACO + PlastOPol models (seeds 3-4 added): river pooled AP50:95 YOLO26s 0.137, RT-DETR-L 0.132, YOLOv8s 0.114; YOLO26s minus RT-DETR-L +0.005 (95% CI -0.011 to 0.021), YOLO26s minus YOLOv8s +0.023 (0.016 to 0.030). See `results/review_r2/`.

CPU latency per image: YOLOv8s 81 ms, YOLO26s 85 ms, RT-DETR-L 415 ms. Full tables are in `results/`.

## Repository layout

| Path | Content |
|---|---|
| `notebooks/full_experiment_log.ipynb` | The Colab notebook used for the experiments, with outputs removed. It is an exploratory log and includes dead ends and re-runs, in particular the RF-DETR attempts. |
| `scripts/` | Standalone scripts for the later stages (see below). |
| `results/` | CSV result tables behind the manuscript. |
| `results/review_r1/` | Class audit and 640 px training/inference check (supervisor review round 1). |
| `results/review_r2/` | Five-seed river results, scene-subset (road / shoreline) results, and the labels of the two independent raters and the id-to-file key (see below). |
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
| `train_rtdetr_80ep.py` | RT-DETR-L at 80 epochs, a convergence check on the 40-epoch budget |
| `review_r2_seeds5_scenes.py` | Five-seed river statistics and final scene-subset AP (reads the id-to-file key, `results/review_r2/rater_key.csv`; adjust the path in the script) |
| `water_baseline_loso.py` | Leave-one-site-out "trained on water" baseline on FloatWaste-Indonesia |

## Scene-subset labels

The 56 TACO test images used for the road and shoreline subsets were shuffled and renamed `img_01` to `img_56`, then rated independently by two authors (Cohen's kappa = 1.00). `results/review_r2/scene_final_labels_two_raters.csv` holds the agreed labels by id; `scene_ai_first_pass.csv` is an earlier first pass by an AI assistant, kept for transparency. The key that maps ids back to TACO file names is `results/review_r2/rater_key.csv` (also archived on Zenodo, see below); it is needed to rebuild the road and shoreline subsets from the TACO test images.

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
- RT-DETR-L had not converged at 40 epochs (validation mAP was still rising); its numbers should be read with that in mind. Extending the same recipe (AMP fp16, automatic AdamW learning rate) to 80 epochs diverged to NaN losses in two of two seeds (epochs 14 and 30), so no longer-training result is reported; `train_rtdetr_80ep.py` is kept for transparency.
- The scripts were developed incrementally in a notebook, so they are not a single one-command pipeline.

## Licence

Code: MIT (see `LICENSE`). Datasets keep their own licences.

## Notes on `results/convergence_latency/convergence.csv`

Validation mAP50:95 (TACO val) per run, taken from each run's `results.csv`: the last value, the range over the last five epochs, the gain over the last ten epochs, and the best epoch. It covers the 20 completed 40-epoch runs (stage 1 screening, stage 2 seed 0, and seeds 1-2). It leaves out three folders on purpose: two copies of stage-2 runs in `_backup_before_seeds`, one run that was stopped at epoch 3 (`yolo26s_taco_seed1`), and the 80-epoch RT-DETR-L run, which is reported separately. The YOLO26s seed-0 run with PlastOPol has no `results.csv` on disk, so its convergence is not in this table. An earlier version of this file was empty by mistake and has been regenerated.

## The "trained on water" baseline

`scripts/water_baseline_loso.py` estimates how well a detector does on the river
frames when it is trained on river imagery, which bounds how much of the
accuracy loss is dataset shift rather than inherent difficulty.

FloatWaste-Indonesia is the only annotated water data here, so it has to serve
as both training and test material. Frames from one clip are near-duplicates, so
the split is by site, not by frame: each of the nine folds trains on eight sites
and predicts on the ninth. Three frames (`img_0017.jpg`, `img_0018.jpg`,
`img_0038.jpg`) carry no site or date in their file names, so they cannot be
assigned to a fold without risking leakage into their own site's fold; they are
left out of training and testing, and the pooled out-of-fold score is over the
remaining 859 frames. The script re-scores the land-trained YOLO26s seed-0
model on exactly those 859 frames (and on all 862 as a consistency check), so
the land and water numbers are compared like for like.

Two variants share the folds: `wateronly` starts from the COCO-pretrained
weights, as the land runs did, and `finetune` starts from the TACO+PlastOPol
seed-0 checkpoint, identified from the training arguments stored inside the
checkpoint file (`args.yaml` in that run folder was overwritten by a later
seed-1 run, while the weights were restored to the seed-0 revision). The contrast between them shows whether the land data
contributes anything once in-domain frames are available.

No model selection is done. Validation during training is switched off and the
last epoch's weights are used, because every river frame is either in the fold's
training set or in its test set, leaving no independent split to select on. The
land-trained runs selected `best.pt` on the TACO validation split, which is
independent of the river frames.

Roughly 770 training frames is little data, so this baseline is a lower bound on
what in-domain training could reach, not a ceiling. It should be reported that
way.
