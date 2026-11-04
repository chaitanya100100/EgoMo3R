"""Interactive viser visualization of EgoMo3R results.

Starts a local viser server and prints a URL; open it in a browser. Shows the
reconstructed scene point cloud, the egocentric camera frustum (with the input
frame textured onto it) and the reconstructed SMPL-X body, all animated over
time. The scene panel toggles each element, and each element has a "cumulative"
checkbox that accumulates frames instead of replacing them.

    python run/visualize.py config ./config/stage4.yaml \
        inputs.dataset_name egoexo4d inputs.sample_name iiith_cooking_58_2___0___8 \
        exp_name my_run

Pass a different stage config (or `optim.stage_number N`) to inspect an earlier
stage. Knobs are environment variables; see VISER_PORT / VIZ_* below.
"""

import os
import sys
from pathlib import Path

import numpy as np
from loguru import logger
from pytorch_lightning import seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.defaults import get_cfg
from model.results import prepare_my_results
from utils.pc_viewer_general import PointCloudViewer

PORT = int(os.environ.get("VISER_PORT", 8080))
# Stride on the H x W point grid. The full 512x512 grid is 262k points per frame
# (21M over 80 frames), which chokes the browser; 2 keeps ~66k per frame.
POINT_STRIDE = int(os.environ.get("VIZ_POINT_STRIDE", 2))
# Drop points whose validity is zero. These are the undistorted fisheye border,
# which carries no depth, so they are never worth drawing.
DROP_INVALID = os.environ.get("VIZ_DROP_INVALID", "1") not in ("0", "false", "False")
POINT_SIZE = float(os.environ.get("VIZ_POINT_SIZE", 0.007))
# The floor loss pulls the floor plane to z = 0 in stages 3 and 4, so the grid
# sits at the origin.
FLOOR_HEIGHT = float(os.environ.get("VIZ_FLOOR_HEIGHT", 0.0))


def prepare_point_cloud(results):
    """Subsample the per-frame point grid and drop invalid points."""
    pc = results["pc_list"]  # f x h x w x 3
    color = results["color_list"]  # f x h x w x 3
    conf = results["conf_list"]  # f x h x w, binary validity

    if POINT_STRIDE > 1:
        s = POINT_STRIDE
        pc, color, conf = pc[:, ::s, ::s], color[:, ::s, ::s], conf[:, ::s, ::s]

    num_frames = len(pc)
    pc = pc.reshape(num_frames, -1, 3).numpy()
    color = color.reshape(num_frames, -1, 3).numpy()
    conf = conf.reshape(num_frames, -1).numpy()

    if DROP_INVALID:
        # Per-frame counts differ after masking, so hand the viewer a list of
        # ragged arrays rather than one stacked array.
        valid = conf > 0.5
        pc = [p[v] for p, v in zip(pc, valid)]
        color = [c[v] for c, v in zip(color, valid)]
        conf = None  # every remaining point is valid; no slider needed

    total = sum(len(p) for p in pc)
    logger.info(f"Showing {total / 1e6:.2f}M points ({total // num_frames} per frame, stride {POINT_STRIDE})")
    return pc, color, conf


def main():
    seed_everything(42)
    cfg = get_cfg()

    assert cfg.inputs.sample_name is not None, "inputs.sample_name must be set"
    assert cfg.exp_name is not None, "exp_name must be set"
    logger.info(f"Visualizing stage {cfg.optim.stage_number} of {cfg.exp_name} / {cfg.inputs.sample_name}")

    results = prepare_my_results(cfg)
    pc, color, conf = prepare_point_cloud(results)

    viewer = PointCloudViewer(port=PORT)

    viewer.add_point_cloud(
        "Scene Points",
        pc,
        colors=color,
        conf=conf,
        static=False,
        point_size=POINT_SIZE,
    )
    viewer.add_camera(
        "Ego Camera",
        results["extrinsics_list"],
        intrinsics=results["intrinsics_list"],
        images=results["color_list"],
        scale=0.1,
        static=False,
    )
    if results["verts_list"] is not None:
        viewer.add_mesh(
            "Body Mesh",
            results["verts_list"],
            faces=results["faces"],
            static=False,
        )

    viewer.add_grid(FLOOR_HEIGHT)
    viewer.lighting(add_manual=False)

    viewer.run()


if __name__ == "__main__":
    main()
