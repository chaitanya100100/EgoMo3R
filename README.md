<div align="center">

# EgoMo3R: Joint Egocentric Motion and Scene Reconstruction

Chaitanya Patel, Yusuke Kato, Rin Takahira, Kazuki Kozuka, Juan Carlos Niebles, Ehsan Adeli

## NeurIPS 2026

[![Project Page](https://img.shields.io/badge/Project%20Page-EgoMo3R-blue)](https://chaitanya100100.github.io/EgoMo3R/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.01627-b31b1b)](https://arxiv.org/abs/2611.01627)
[![Interactive Results](https://img.shields.io/badge/Interactive-3D%20Results-success)](https://chaitanya100100.github.io/EgoMo3R/interactive/)

</div>

---

EgoMo3R reconstructs both the 3D scene and the camera wearer's 3D body motion from a single egocentric
video, in one shared world frame. This repository is the public code for the paper, and it reproduces
the results on the example sequences bundled in `assets/`, so no dataset download is needed to get started.

## Setup

### 1. Environment

```bash
git clone https://github.com/chaitanya100100/EgoMo3R.git
cd EgoMo3R
conda create -n egomo3r python=3.10 -y && conda activate egomo3r
```

Then install PyTorch for your CUDA version from [pytorch.org](https://pytorch.org), including
**torchvision** (EgoMo3R uses its RAFT optical flow).

### 2. Motion prior

The body prior is a conditional motion diffusion model that lives in its own repository,
[chaitanya100100/motion_diffusion](https://github.com/chaitanya100100/motion_diffusion). EgoMo3R
uses it as the `modiff` package:

```bash
git clone https://github.com/chaitanya100100/motion_diffusion.git third_party/motion_diffusion
pip install -r third_party/motion_diffusion/requirements.txt
pip install -e third_party/motion_diffusion
```

The install has to be **editable**: `modiff` loads SMPL-X and its normalization statistics from the
`data/` directory beside the package, so the checkout needs to stay where it is.

### 3. Install EgoMo3R

```bash
pip install -r requirements.txt
```

### 4. Weights

```bash
# Motion prior checkpoint and normalization statistics.
hf download chaitanya100100/egomo3r-motion-prior \
    --local-dir third_party/motion_diffusion/data --include "checkpoints/*" "processed/*"

# SAM 2, for floor / object segmentation (~900 MB).
bash checkpoints/download_sam2.sh
```

SMPL-X needs a registration: get `SMPLX_NEUTRAL.npz` from
[smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) and put it at
`third_party/motion_diffusion/data/smpl_data/smplx/SMPLX_NEUTRAL.npz`.

MoGe-2, Grounding DINO and CoTracker3 weights download themselves on first use. Afterwards:

```
checkpoints/
└── sam2.1_hiera_large.pt
third_party/motion_diffusion/data/
├── smpl_data/smplx/SMPLX_NEUTRAL.npz
├── checkpoints/amass_v1_ait_unet/{hparams.yaml,last.ckpt}
└── processed/v1_ait_amass_w80_stats.pt
```

To check the motion prior on its own, which should report a head position error of about 2.5 cm:

```bash
(cd third_party/motion_diffusion && python modiff/run/sanity_check.py)
```

## Quick start

Reconstruct a bundled example sequence by running all four stages:

```bash
bash run/run_all_stages.sh
```

`assets/` holds two sequences. The command above runs `iiith_cooking_58_2___0___8`; pass
`20230727_s0_joanne_white_act1_5cv2fd___481___489` as the first argument to run the other one.

Then open the result in an interactive viewer, which prints a URL (`http://localhost:8080`):

```bash
python run/visualize.py config ./config/stage4.yaml \
    inputs.sample_name iiith_cooking_58_2___0___8
```

Stages can also be run one at a time with `run/optimize.py`. Each stage loads the previous stage's
output, so run them in order.

Any config value can be overridden as `key value` on the command line (see `config/defaults.py`).
A stage that already has saved results is skipped; pass `overwrite True` to force it to rerun.

### Outputs

```
outputs/<dataset_name>/<sample_name>/
├── depths/                 # cached MoGe-2 depth            (~160 MB)
├── flows/                  # cached RAFT forward+backward    (~474 MB)
├── tracks/                 # cached CoTracker3 tracks        (~6 MB)
├── object_segmentation/    # cached Grounding DINO + SAM 2   (~240 MB)
└── <exp_name>/
    ├── hparams.yaml
    ├── {1,2,3,4}_aria_traj_T.pth        # head trajectory, 1 x T x 4 x 4
    ├── {1,2,3,4}_log_depth_scales.pth   # per-frame log depth scale
    └── {1,2,3,4}_smpl_params.pth        # SMPL-X global_orient / body_pose / betas / transl
```

## Notes

- **Intrinsics are hardcoded** to the Project Aria RGB camera. Videos are undistorted to 512x512 with
  a focal length of 150 px (`load_aria_intrinsics` in `model/inputs.py`). Other cameras, or a different
  undistortion resolution or focal length, need that function changed.
- **The motion prior expects 10 fps** and was trained on 80-frame (8 s) windows. Longer sequences are
  handled by sliding-window sampling; other frame rates are not.
- **Optimization runs in float32.** If you hit a gradient explosion, rerun that stage with
  `optim.dtype float64`.

## Citation

```bibtex
@inproceedings{patel2026egomo3r,
  title={EgoMo3R: Joint Egocentric Motion and Scene Reconstruction},
  author={Patel, Chaitanya and Kato, Yusuke and Takahira, Rin and Kozuka, Kazuki and Niebles, Juan Carlos and Adeli, Ehsan},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
