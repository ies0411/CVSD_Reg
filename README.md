# CVSD-Reg

**Cross-Modal Visual Semantic Prior Distillation for Robust LiDAR Registration**  
[AAAI 2027](https://aaai.org/) · [Project page](https://ies0411.github.io/CVSD_prj/)

> Code release is in progress. This repository currently hosts the README / usage overview; full source and checkpoints will follow.

---

## Repository layout

```
cvsd/                       core library
  models/                   PTv3 student, DINOv2 teacher, registration head
  distill/                  Stage-1 distillation losses + RGB→LiDAR projection
  loss/                     Stage-2 correspondence + pose losses
  solvers/                  mini-RANSAC + LGR
  datasets/                 KITTI / nuScenes / HeLiPR loaders
  utils/                    SE(3), metrics, seeding, paths
tools/
  pretrain_distill.py       Stage-1 pretraining
  finetune_registration.py  Stage-2 fine-tuning
  inference.py              register two LiDAR scans
  eval/                     KITTI / nuScenes / HeLiPR evaluation
configs/                    Stage-1 / Stage-2 / HeLiPR eval configs
```

**Not included in this repository yet (will be released with the full code):**

- `thirdparty/PointTransformerV3/` — clone as below
- trained `.pt` / `.pth` checkpoints — see **Checkpoints**

---

## Setup

Python 3.10, PyTorch 2.x with CUDA.

```bash
pip install -r requirements.txt
# Also install spconv and torch-scatter matching your CUDA / torch build.
# flash-attn is optional (SDPA fallback in cvsd/models/ptv3_sdpa.py).
```

### PTv3 backbone (required)

```bash
mkdir -p thirdparty
git clone https://github.com/Pointcept/PointTransformerV3.git thirdparty/PointTransformerV3
```

The student loader expects `thirdparty/PointTransformerV3` next to this README.

### Dataset roots

```bash
export CVSD_DATA_ROOT=/path/to/datasets          # optional umbrella root
export CVSD_KITTI_ROOT=/path/to/kitti/dataset
export CVSD_NUSCENES_ROOT=/path/to/nuscenes
export CVSD_HELIPR_ROOT=/path/to/HeLiPR
```

Defaults fall back to `./data/...` if unset. See `cvsd/utils/data_paths.py`.

---

## Checkpoints

Trained weights are **not** included in this code release (file-size limits).
Checkpoints will be released with the full code. For now, set `--ckpt` to a local Stage-2 `.pt` after training.

Expected layout when using local weights:

```
checkpoints/finetune_stage2/best.pt
```

---

## Inference

```bash
python tools/inference.py \
    --ckpt checkpoints/finetune_stage2/best.pt \
    --src path/to/source.bin --tgt path/to/target.bin
```

Pipeline: PTv3 features → superpoint mutual-NN + confidence head →
mini-RANSAC → LGR. Default recipe uses 2048 superpoints, top-512 correspondences,
and 50 LGR iterations.

---

## Evaluation

```bash
# KITTI odometry (555 pairs, seq 08-10)
python tools/eval/eval_kitti.py --ckpt checkpoints/finetune_stage2/best.pt

# nuScenes (500 val pairs, 1-5 m gap)
python tools/eval/eval_nuscenes.py --ckpt checkpoints/finetune_stage2/best.pt \
    --version v1.0-trainval --split val --pair_gap_m 1.0 --max_gap_m 5.0 --n_pairs 500

# HeLiPR zero-shot cross-sensor (600 pairs, 4 sensors)
python tools/eval/eval_helipr_crosssensor.py \
    --config configs/eval_helipr_3scene.yaml \
    --ckpt checkpoints/finetune_stage2/best.pt
```

Headline strict success rate (0.5 m and 1°), one checkpoint and one recipe:

| KITTI | nuScenes | HeLiPR (overall) | Velodyne-16 |
| ----- | -------- | ---------------- | ----------- |
| 97.7  | 99.0     | 99.3             | 97.3        |

---

## Training

```bash
# Stage-1: cross-modal distillation (nuScenes + KITTI RGB-LiDAR pairs)
torchrun --nproc_per_node=<N> tools/pretrain_distill.py \
    --config configs/pretrain_distill_v12.yaml

# Stage-2: registration fine-tuning (set init_from to the Stage-1 checkpoint)
torchrun --nproc_per_node=<N> tools/finetune_registration.py \
    --config configs/finetune_v12_dropout.yaml
```

Update `init_from` in `configs/finetune_v12_dropout.yaml` (or pass `--init_from`)
before Stage-2.
