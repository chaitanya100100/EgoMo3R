import glob
import os

from yacs.config import CfgNode as CN

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_C = CN()

_C.inputs = CN()
_C.inputs.frames_dir = None
_C.inputs.masks_dir = None
_C.inputs.dataset_name = "test"
_C.inputs.sample_name = None
_C.inputs.crop = False

# Where <dataset_name>/<sample_name>/{*_undistorted,*_undistorted_masks}/ live.
# The bundled example sequence is under ./assets.
_C.data_root = os.path.join(REPO_ROOT, "assets")
# Where precomputed inputs (depth/flow/tracks/segmentation) and optimization
# results are written: <output_root>/<dataset_name>/<sample_name>/. Those caches
# are keyed by predictor settings only, not by the input pixels, so if you swap a
# sample's frames (e.g. image directory <-> video) delete that sample's depths/,
# flows/, tracks/ and object_segmentation/ directories.
_C.output_root = os.path.join(REPO_ROOT, "outputs")

_C.depth_predictor = "moge2"
_C.segmentor = "v2"
_C.point_tracker = "cotracker3"

# Motion prior: a directory with hparams.yaml and last.ckpt, trained with the
# `modiff` package in third_party/motion_diffusion (see Setup in README.md).
_C.motion_prior_path = os.path.join(
    REPO_ROOT, "third_party", "motion_diffusion", "data", "checkpoints", "amass_v1_ait_unet"
)

# SAM 2 checkpoint used by the Grounded-SAM-2 floor/object segmentor. Download
# with checkpoints/download_sam2.sh. The config name is resolved by hydra from
# inside the installed sam2 package, so it is not a filesystem path.
_C.sam2_checkpoint = os.path.join(REPO_ROOT, "checkpoints", "sam2.1_hiera_large.pt")
_C.sam2_model_config = "configs/sam2.1/sam2.1_hiera_l.yaml"

_C.optim = CN()
_C.optim.use_mad_filtering = True
_C.optim.remove_moving_objects = False
_C.optim.track_loss_after = 0.5  # after this percentage of the total iterations, enable track loss
_C.optim.stage_number = 1
_C.optim.lr = 1e-2
_C.optim.num_iters = 2000
_C.optim.log_every = 20
_C.optim.dtype = "float32"
_C.optim.initialize_extrinsics_from_flow = False
_C.optim.optimize_aria_traj_T = True
_C.optim.optimize_depth_scales = False
_C.optim.use_floor_loss = False
_C.optim.use_guidance = False
_C.optim.depth_scale_prior_loss_weight = 0.005
_C.optim.floor_loss_weight = 0.005
_C.optim.track_loss_weight = 1.0


_C.seed = 42
_C.output_path = None
_C.exp_name = "egomo3r"
_C.method_name = None  # used for quick visualization and eval
_C.overwrite = False


def get_cfg_defaults():
    """Get a yacs CfgNode object with default values for my_project."""
    # Return a clone so that the defaults will not be altered
    # This is for the "local variable" use pattern
    return _C.clone()


def get_one_name(pattern):
    paths = glob.glob(pattern)
    assert len(paths) == 1, f"Expected 1 path, got {len(paths)}: {paths} for pattern {pattern}"
    return paths[0]


def find_frames_input(sample_dir, suffix):
    """Locate a frame sequence, which may be a directory of images or a video.

    A directory wins if both are present, since images are the original pixels
    and a video of them is re-encoded.
    """
    from model.inputs import VIDEO_SUFFIXES

    dirs = glob.glob(f"{sample_dir}/*{suffix}/")
    if len(dirs) > 0:
        assert len(dirs) == 1, f"Expected 1 directory, got {len(dirs)}: {dirs}"
        return dirs[0]

    videos = [p for p in glob.glob(f"{sample_dir}/*{suffix}.*") if p.lower().endswith(VIDEO_SUFFIXES)]
    assert len(videos) == 1, (
        f"Expected one '*{suffix}/' directory or one '*{suffix}.<video>' file "
        f"in {sample_dir}, got {videos}"
    )
    return videos[0]


def sanitize_config(cfg):

    sample_dir = f"{cfg.data_root}/{cfg.inputs.dataset_name}/{cfg.inputs.sample_name}"

    if cfg.inputs.frames_dir is None and cfg.inputs.sample_name is not None:
        assert cfg.inputs.masks_dir is None
        assert cfg.inputs.dataset_name is not None
        cfg.inputs.frames_dir = find_frames_input(sample_dir, "_undistorted")
        cfg.inputs.masks_dir = find_frames_input(sample_dir, "_undistorted_masks")

    if cfg.output_path is None and cfg.inputs.sample_name is not None:
        assert cfg.inputs.dataset_name is not None
        cfg.output_path = f"{cfg.output_root}/{cfg.inputs.dataset_name}/{cfg.inputs.sample_name}"

        if cfg.inputs.crop:
            cfg.output_path = f"{cfg.output_path}/crop"

    return cfg


def get_cfg():
    import sys

    cfg = get_cfg_defaults()
    argv = sys.argv.copy()

    if len(argv) > 1 and argv[1].startswith("--f="):
        print("Notebook env detected")
        argv = argv[1:]

    if len(argv) > 1:
        if argv[1] == "config":
            cfg.merge_from_file(argv[2])
            argv = argv[3:]
        else:
            argv = argv[1:]
        cfg.merge_from_list(argv)

    cfg = sanitize_config(cfg)

    cfg.freeze()
    return cfg
