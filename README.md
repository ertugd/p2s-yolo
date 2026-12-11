# P2S-YOLO: A Stride-4 Head and Staged Training for Small Object Detection in Remote Sensing Images

![Detections on a DIOR test image](assets/detections.jpg)

*DIOR test image, seed 0, confidence ≥ 0.25. Left: ground truth. Middle: YOLOv11n-control. Right: P2S-YOLO. Green: correct; red: false detection; yellow dashed: missed object. Image from the DIOR dataset (Li et al., 2020).*

P2S-YOLO adds a stride-4 detection head, the **P2** head, to YOLOv11n (Ultralytics) and trains it in two **S**tages:

1. **Stage 1.** YOLOv11n is trained on DIOR from the COCO-pre-trained weights.
2. **Stage 2.** The trained YOLOv11n weights are copied into the P2 architecture with a layer-aligned transfer (`Modules/transfer.py`), and the model is trained for 100 more epochs. The new P2 layers start from a random initialization.

A control model, **YOLOv11n-control**, receives exactly the same second stage without the P2 head. Thus the comparison of P2S-YOLO with YOLOv11n-control gives the effect of the head alone, with the same initialization and the same budget of 100 + 100 epochs. **YOLOv11n-P2** has the head but is trained only in stage 1.

| | YOLOv11n | P2S-YOLO |
|---|---|---|
| Detection levels | strides 8, 16, 32 | strides **4**, 8, 16, 32 |
| Parameters | 2.59 M | 2.66 M (+2.9 %) |
| GFLOPs at 640 × 640 | 6.4 | 10.3 |

P2S-YOLO uses only standard Ultralytics layers (`Modules/cfg/yolo11n-p2.yaml`), so no layer registration is needed.

## Results on DIOR

Random 7:2:1 partition of all 23,463 DIOR images with seed 0 (`prepare_dior.py --split r721 --seed 0`), test subset of 2,347 images and 18,005 objects. Values are test results in %, mean ± standard deviation over the seeds 0, 1 and 2.

| Model | Stages | P | R | mAP50 | mAP75 | mAP50–95 | AP_S | AR_S | ms / FPS |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv11n | 1 | 89.62 ± 0.70 | 81.67 ± 0.37 | 87.80 ± 0.27 | 70.65 ± 0.15 | 65.47 ± 0.24 | 28.07 ± 0.92 | 40.78 ± 1.74 | 2.55 / 235 |
| YOLOv11n-P2 | 1 | 89.47 ± 0.75 | 81.79 ± 0.61 | 88.08 ± 0.08 | 70.78 ± 0.20 | 65.45 ± 0.11 | 30.39 ± 0.57 | 44.51 ± 0.80 | 4.40 / 166 |
| YOLOv11n-control | 1 + 2 | **90.45 ± 0.50** | 82.24 ± 0.24 | 88.11 ± 0.04 | 70.83 ± 0.15 | 65.78 ± 0.18 | 29.61 ± 0.46 | 41.89 ± 0.57 | 2.55 / 245 |
| **P2S-YOLO** | 1 + 2 | 89.34 ± 0.48 | **82.94 ± 0.32** | **88.71 ± 0.05** | **72.26 ± 0.19** | **66.44 ± 0.07** | **31.44 ± 0.81** | **45.90 ± 1.77** | 4.50 / 161 |

Inference time per image and FPS with pre-processing and NMS on an NVIDIA GeForce RTX 4060, 8 GB.

Statistical tests of the paper, P2S-YOLO against YOLOv11n-control:

- Two-level bootstrap over seeds and test images, 1,000 iterations: mAP50–95 gain **+0.65 points, 95 % CI 0.12 to 1.21**.
- Clustered McNemar test with the image as the independent unit (Obuchowski, 1998), small objects, τ = 0.25: p = 0.011, < 0.001 and < 0.001 for the seeds 0, 1 and 2. The equal-weight test of Durkalski et al. (2003) is reported as a check (p = 0.18, 0.032, 0.005). Recall of small objects 78.1 % → 80.2 %.
- Largest class gains, AP50: storage tank +3.40, vehicle +2.88 points.

On **VisDrone2019-DET** test-dev, with the same two-stage design and three seeds, P2S-YOLO reached 15.89 ± 0.05 % mAP50–95 against 14.87 ± 0.20 % for YOLOv11n-control. The recall of small objects increased from 25.4 % to 28.2 %. Two-level bootstrap of the gain on the exported predictions: +0.97 points, 95 % CI 0.63 to 1.37.

## Repository structure

```
p2s-yolo/
├── train.py                 # training + test evaluation of the four models
├── summarize.py             # mean ± SD over the seeds from runs/*/test_metrics.json
├── coco_eval.py             # COCO-style AP / AR by object size
├── paths.py                 # dataset locations (environment variables P2S_DIOR_ROOT, P2S_VISDRONE_ROOT)
├── prepare_dior.py          # DIOR -> YOLO format, official or random 7:2:1 partition
├── prepare_visdrone.py      # VisDrone2019-DET -> YOLO format
├── benchmark_dior.py        # preliminary benchmark of nano YOLO models on the official partition
├── Modules/
│   ├── transfer.py          # layer-aligned weight transfer
│   └── cfg/yolo11n-p2.yaml  # P2 architecture
├── analysis/                # statistics and figures of the paper
│   ├── config.py            # paths
│   ├── run_val.py           # repeated test evaluation that stores the predictions of every image
│   ├── lib.py               # matching, AP engine, clustered McNemar
│   ├── p1_stats.py          # two-level bootstrap, clustered McNemar, sensitivity, error analysis, RM-ANOVA, Friedman
│   ├── p1_vis.py            # VisDrone comparison
│   ├── gradcam.py, cam_stats.py, fig_cam.py   # class-level Grad-CAM at all head levels
│   ├── qual.py              # detection examples
│   └── fig_arch.py          # architecture figure
├── runs/                    # trained models of the paper, see below
└── results/
    ├── paper/               # statistics JSON files of the paper
    └── official/benchmark/  # preliminary benchmark on the official DIOR partition
```

## Trained models

`runs/<data>/<stage>/<model>_s<seed>/` contains `weights/best.pt`, `args.yaml`, `results.csv` and `test_metrics.json` of each run of the paper.

| Folder | Model | Seeds |
|---|---|---|
| `runs/dior/stage1/baseline_s*` | YOLOv11n | 0, 1, 2 |
| `runs/dior/stage1/p2_s*` | YOLOv11n-P2 | 0, 1, 2 |
| `runs/dior/stage2/control_s*` | YOLOv11n-control | 0, 1, 2 |
| `runs/dior/stage2/p2s_s*` | **P2S-YOLO** | 0, 1, 2 |
| `runs/dior/stage2/p2s_b16_s0` | P2S-YOLO, batch 16 | 0 |
| `runs/visdrone/stage1/baseline_s*` | YOLOv11n on VisDrone | 0, 1, 2 |
| `runs/visdrone/stage2/control_s*`, `runs/visdrone/stage2/p2s_s*` | YOLOv11n-control and P2S-YOLO on VisDrone | 0, 1, 2 |

```python
from ultralytics import YOLO
model = YOLO("runs/dior/stage2/p2s_s0/weights/best.pt")
results = model.predict("image.jpg", imgsz=640, conf=0.25)
```

## Installation

Tested with Python 3.12.9, PyTorch 2.13.0 with CUDA 13.0 and Ultralytics 8.4.118.

```bash
pip install -r requirements.txt
```

## Data

By default, the repository is expected at `Dior/code/p2s-yolo`, with DIOR in `Dior/dataset` and VisDrone in `<parent of Dior>/VisDrone2019-DET`. Set `P2S_DIOR_ROOT` or `P2S_VISDRONE_ROOT` to use other folders.

```bash
python prepare_dior.py --split r721 --seed 0   # partition of the paper -> dataset/yolo_721_s0
python prepare_dior.py                         # official partition -> dataset/yolo, for benchmark_dior.py
python prepare_visdrone.py                     # train 6,471 / val 548 / test = test-dev 1,610
```

## Training and evaluation

```bash
python train.py --data dior --exp baseline p2 --seeds 0 1 2      # stage 1
python train.py --data dior --exp control p2s --seeds 0 1 2      # stage 2, starts from runs/dior/stage1/baseline_s0
python train.py --data dior --exp p2s --batch 16 --seeds 0       # additional run with batch 16
python train.py --data visdrone --exp baseline --seeds 0 1 2
python train.py --data visdrone --exp control p2s --seeds 0 1 2
python summarize.py --data dior
```

Settings: 100 epochs per stage, 640 × 640 pixels, SGD with a base learning rate of 0.01, deterministic mode. Models with the P2 head use a batch of 8, the other models a batch of 16. The library accumulates the gradients to a nominal batch of 64, so all models have the same effective batch. The seed changes both the weight initialization and the order of the training images. Each run writes `test_metrics.json` with the COCO-style AP and AR by object size. An interrupted run continues when the same command is started again.

## Statistical analysis of the paper

```bash
cd analysis
python run_val.py dior dior__stage1__baseline_s{0,1,2} dior__stage1__p2_s{0,1,2} \
                       dior__stage2__control_s{0,1,2} dior__stage2__p2s_s{0,1,2} dior__stage2__p2s_b16_s0
python p1_stats.py                       # bootstrap, clustered McNemar, sensitivity, error analysis, ANOVA
python run_val.py vis visdrone__stage2__control_s{0,1,2} visdrone__stage2__p2s_s{0,1,2}
python p1_vis.py
python gradcam.py dior 150 p1 dior__stage2__control_s0 dior__stage2__p2s_s0
python cam_stats.py p1 dior__stage2__control_s0 dior__stage2__p2s_s0
python fig_arch.py
```

The repeated test evaluation of the paper ran on the CPU of an Apple M4 Max computer with 14 CPU cores, a 32-core GPU and 36 GB of unified memory. It gave the same mAP values as the GPU evaluation within 0.02 points. Results are written to `analysis/out/`. The JSON files of the paper are in `results/paper/`.

## Citation

The paper is under review. The citation will be added after publication.

```
E. Doğruluk and S. Akleylek, "P2S-YOLO: A stride-4 head and staged training for small object detection in remote sensing images," under review.
```

## Acknowledgment

This work was supported by the Scientific Research Projects Coordination Unit, BAP, of Istiklal University of Science and Technology under Project Number 2026/2-1.

This code builds on [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. The datasets are DIOR (Li et al., ISPRS JPRS 2020) and VisDrone2019-DET (Zhu et al., TPAMI 2022).
