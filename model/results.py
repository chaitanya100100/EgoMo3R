import os
import torch
import numpy as np
from loguru import logger
from einops import repeat, rearrange
from typing import Sequence
import yaml


from utils.geometry import rot_trans_to_matrix
from model.motion_prior import get_smpl, evaluate_smpl
from model.inputs import prepare_batch, Batch
from model.segmentor import compute_segmentation, ObjectMasks
from model.depth_predictor import compute_depths, Depths
from model.projection import (
    sample_image_grid,
    unproject,
    homogenize_points,
    transform_cam2world,
)
from utils.torch_utils import to_tensor, to_numpy, to_device

from model.utils import (
    frame_switch_traj,
    frame_switch,
    frame_switch_smpl_params,
    frame_switch_verts,
    compute_masks,
)


def has_results(cfg, stage_number):
    if stage_number is None:
        stage_number = cfg.optim.stage_number
    is_aria_traj_T_saved = os.path.exists(f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_aria_traj_T.pth")
    is_log_depth_scales_saved = os.path.exists(f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_log_depth_scales.pth")
    is_smpl_params_saved = os.path.exists(f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_smpl_params.pth")

    assert (
        is_aria_traj_T_saved == is_log_depth_scales_saved == is_smpl_params_saved
    ), "All three files must be saved or not saved"
    is_saved = is_aria_traj_T_saved and is_log_depth_scales_saved and is_smpl_params_saved
    return is_saved


def save_results(
    stage_number: int,
    cfg,
    aria_traj_T: torch.Tensor,
    log_depth_scales: torch.Tensor,
    smpl_params: torch.Tensor,
):
    aria_traj_T = aria_traj_T.detach().cpu()
    log_depth_scales = log_depth_scales.detach().cpu()
    torch.save(aria_traj_T, f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_aria_traj_T.pth")
    torch.save(log_depth_scales, f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_log_depth_scales.pth")
    torch.save(smpl_params, f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_smpl_params.pth")
    logger.info(f"Saved results to {cfg.output_path}/{cfg.exp_name}/{stage_number}_aria_traj_T.pth")


def load_results(
    stage_number: int,
    cfg,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aria_traj_T = torch.load(f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_aria_traj_T.pth", map_location=device)
    log_depth_scales = torch.load(
        f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_log_depth_scales.pth", map_location=device
    )
    smpl_params = torch.load(f"{cfg.output_path}/{cfg.exp_name}/{stage_number}_smpl_params.pth", map_location=device)
    logger.info(f"Loaded results from {cfg.output_path}/{cfg.exp_name}/{stage_number}_aria_traj_T.pth")
    return aria_traj_T.detach(), log_depth_scales.detach(), smpl_params


def local2global_pose(local_pose, kintree):
    # Thanks to EgoEgo
    # local_pose: ... X J X 3 X 3
    global_pose = local_pose.clone()
    for jId in range(len(kintree)):
        parent_id = kintree[jId]
        if parent_id >= 0:
            global_pose[..., jId, :, :] = torch.matmul(global_pose[..., parent_id, :, :], global_pose[..., jId, :, :])
    return global_pose


def smpl_out_to_skel_bones_head(full_pose, kp3d):
    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
    head_idx, leye_idx = 15, 23

    head_rot = local2global_pose(full_pose, parents)[:, head_idx, :, :]  # T x 3 x 3
    head_trans = kp3d[:, leye_idx, :]  # T x 3
    Rz = torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]).float().to(head_rot.device)
    head_T = rot_trans_to_matrix(head_rot @ Rz, head_trans)  # T x 4 x 4

    skel = kp3d[:, :22]
    skel_bones = [(i + 1, p) for i, p in enumerate(parents[1:])]

    return skel, skel_bones, head_T


def prepare_my_results(cfg, stage_number=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if stage_number is None:
        stage_number = cfg.optim.stage_number

    assert has_results(cfg, stage_number), f"Results not saved for stage {stage_number}"

    # -----------------------------------------------------------------------------------------------
    # Load inputs and precompute stuff
    # -----------------------------------------------------------------------------------------------
    batch: Batch = prepare_batch(cfg.inputs.frames_dir, cfg.inputs.masks_dir, cfg.inputs.crop).to(device)
    logger.info(f"Loaded {batch}")
    b, f, _, h, w = batch.videos.shape

    depths: Depths = compute_depths(batch, cfg)
    depths.depths = torch.clamp(depths.depths, min=1e-6)
    obj_segs = None
    obj_segs: ObjectMasks = compute_segmentation(batch, cfg)
    masks = compute_masks(batch, depths, obj_segs, cfg.optim.remove_moving_objects)  # b x f x h x w
    aria_traj_T, log_depth_scales, smpl_params = load_results(stage_number, cfg)

    # -----------------------------------------------------------------------------------------------
    # Compute results
    # -----------------------------------------------------------------------------------------------
    depth_scales = torch.nn.functional.interpolate(
        log_depth_scales, size=(h, w), mode="bilinear", align_corners=False
    ).exp()  # b x f x h x w
    extrinsics = frame_switch_traj(aria_traj_T)
    if smpl_params is not None:

        smpl = get_smpl().to(device)
        smpl_params = frame_switch_smpl_params(smpl_params, smpl)
        kp3d, verts, full_pose = evaluate_smpl(smpl, smpl_params)
        faces = smpl.faces

        skel, skel_bones, head_T = smpl_out_to_skel_bones_head(full_pose, kp3d)

    else:
        verts = None
        faces = None
        skel = None
        skel_bones = None
        head_T = None

    # Camera space points
    surfaces = unproject(
        sample_image_grid((h, w), device=device)[0],  # h x w x 2
        depths.depths * depth_scales,  # b x f x h x w
        rearrange(batch.intrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 3 x 3
    )  # b x f x h x w x 3
    # transform to world space
    xyz = transform_cam2world(
        homogenize_points(surfaces),  # b x f x h x w x 4
        rearrange(extrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 4 x 4
    )[..., :3]

    pc_list = xyz[0]  # f x h x w x 3
    color_list = batch.videos[0].permute(0, 2, 3, 1)  # f x h x w x 3
    conf_list = masks[0].float()  # f x h x w
    intrinsics_list = batch.intrinsics[0]  # f x 3 x 3
    extrinsics_list = extrinsics[0]  # f x 4 x 4
    verts_list = verts
    skel_list = skel  # T x 22 x 3
    faces = faces
    skel_bones = skel_bones

    return to_device(
        {
            "pc_list": pc_list,
            "color_list": color_list,
            "conf_list": conf_list,
            "intrinsics_list": intrinsics_list,
            "extrinsics_list": extrinsics_list,
            "verts_list": verts_list,
            "skel_list": skel_list,
            "skel_bones": skel_bones,
            "head_T": head_T,
            "faces": faces,
        },
        "cpu",
    )


def save_hparams(cfg):
    hparams = yaml.safe_load(cfg.dump())
    os.makedirs(f"{cfg.output_path}/{cfg.exp_name}", exist_ok=True)
    with open(f"{cfg.output_path}/{cfg.exp_name}/hparams.yaml", "w") as file:
        yaml.dump(hparams, file, sort_keys=False)
