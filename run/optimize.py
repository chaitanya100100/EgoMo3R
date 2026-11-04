"""EgoMo3R optimization. One stage per invocation; run stages 1-4 in order.

Odd stages reconstruct the scene (camera trajectory + per-frame depth scales) by
optimizing flow / track / floor losses. Even stages reconstruct body motion by
sampling the motion diffusion prior conditioned on the current head trajectory,
with stage 4 additionally using guidance. Each stage loads the previous stage's
results, so they must be run in order:

    python run/optimize.py config ./config/stage1.yaml \
        inputs.dataset_name egoexo4d inputs.sample_name iiith_cooking_58_2___0___8 \
        exp_name my_run
"""

import os
import sys
from pathlib import Path
from typing import Sequence

import torch
from einops import rearrange
from loguru import logger
from pytorch_lightning import seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.defaults import get_cfg
from model.depth_predictor import Depths, compute_depths
from model.flow_predictor import Flows, compute_flows
from model.inputs import Batch, prepare_batch
from model.loss import (
    closed_form_extrinsics_with_flow,
    compute_flow_loss,
    compute_floor_loss,
    compute_track_loss,
)
from model.motion_prior import MotionPrior, get_motion_prior
from model.projection import (
    homogenize_points,
    sample_image_grid,
    transform_cam2world,
    unproject,
)
from model.results import has_results, load_results, save_hparams, save_results
from model.segmentor import ObjectMasks, compute_segmentation
from model.track_predictor import Tracks, compute_tracks, update_track_visibility
from model.utils import compute_masks, frame_switch_traj
from utils.geometry import T_9d_to_16d, T_16d_to_9d


def scene_reconstruction_optim(
    *,
    batch: Batch,
    flows: Flows,
    depths: Depths,
    tracks: Sequence[Tracks],
    masks: torch.Tensor,
    obj_segs: ObjectMasks,
    log_depth_scales: torch.Tensor,
    aria_traj_T: torch.Tensor,
    optimize_aria_traj_T: bool,
    optimize_depth_scales: bool,
    depth_scale_prior_loss_weight: float,
    use_floor_loss: bool,
    floor_loss_weight: float,
    dtype: torch.dtype,
    lr: float,
    num_iters: int,
    log_every: int,
    use_mad_filtering: bool,
    track_loss_after: float,
    track_loss_weight: float,
    stage_number: int,
):

    # -----------------------------------------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------------------------------------
    b, f, _, h, w = batch.videos.shape
    device = batch.videos.device

    # -----------------------------------------------------------------------------------------------
    # Convert to correct dtype
    # -----------------------------------------------------------------------------------------------
    flows.forward = flows.forward.to(dtype)
    flows.backward = flows.backward.to(dtype)
    flows.forward_mask = flows.forward_mask.to(dtype)
    flows.backward_mask = flows.backward_mask.to(dtype)
    depths.depths = depths.depths.to(dtype)
    depths.masks = depths.masks.to(dtype)
    for track in tracks:
        track.xy = track.xy.to(dtype)
    batch.videos = batch.videos.to(dtype)
    batch.masks = batch.masks.to(dtype)
    batch.intrinsics = batch.intrinsics.to(dtype)
    batch.extrinsics = batch.extrinsics.to(dtype) if batch.extrinsics is not None else None
    obj_segs.masks = obj_segs.masks.to(dtype)

    # -----------------------------------------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------------------------------------
    if log_depth_scales is None:
        log_depth_scales = torch.zeros(b, f, 1, 1, device=device, dtype=dtype)
    log_depth_scales = log_depth_scales.to(dtype)

    if aria_traj_T is None:
        logger.warning("Computing initial extrinsics from flow")
        extrinsics = closed_form_extrinsics_with_flow(batch, flows, depths, log_depth_scales)
        aria_traj_T = frame_switch_traj(extrinsics)
    aria_traj_T = aria_traj_T.to(dtype)
    tracks_to_use = tracks

    # -----------------------------------------------------------------------------------------------
    # Prepare for optimization
    # -----------------------------------------------------------------------------------------------
    vars_to_optimize = []
    aria_traj_T_9d = T_16d_to_9d(aria_traj_T.detach().clone())
    if optimize_aria_traj_T:
        aria_traj_T_9d = torch.nn.Parameter(aria_traj_T_9d)
        vars_to_optimize.append(aria_traj_T_9d)
    if optimize_depth_scales:
        log_depth_scales = torch.nn.Parameter(log_depth_scales)
        vars_to_optimize.append(log_depth_scales)

    assert len(vars_to_optimize) > 0, "No variables to optimize"
    optimizer = torch.optim.Adam(vars_to_optimize, lr=lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[(5 * num_iters) // 8, (7 * num_iters) // 8], gamma=0.1
    )

    # -----------------------------------------------------------------------------------------------
    # Optimization loop
    # -----------------------------------------------------------------------------------------------
    prev_loss = 1e6
    surfaces = None
    use_track_loss = False
    for i in range(num_iters):
        optimizer.zero_grad()
        # Get stuff
        aria_traj_T = T_9d_to_16d(aria_traj_T_9d)
        extrinsics = frame_switch_traj(aria_traj_T)
        depth_scales = torch.nn.functional.interpolate(
            log_depth_scales, size=(h, w), mode="bilinear", align_corners=False
        ).exp()  # b x f x h x w

        # Default losses
        flow_loss = torch.tensor(0.0, device=device)
        track_loss = torch.tensor(0.0, device=device)
        floor_loss = torch.tensor(0.0, device=device)
        depth_scale_prior_loss = torch.tensor(0.0, device=device)

        # If optmizing depth scales, we need to recompute the surfaces
        # backproject depth to get camera space points
        if surfaces is None or optimize_depth_scales:
            surfaces = unproject(
                sample_image_grid((h, w), device=device, dtype=dtype)[0],  # h x w x 2
                depths.depths * depth_scales,  # b x f x h x w
                rearrange(batch.intrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 3 x 3
            )  # b x f x h x w x 3

        flow_loss = compute_flow_loss(flows, surfaces, extrinsics, batch.intrinsics, masks, use_mad_filtering)
        if i == int(track_loss_after * num_iters):
            use_track_loss = True
            prev_loss = 1e6
        if use_track_loss:
            track_loss = compute_track_loss(tracks_to_use, surfaces, extrinsics, batch.intrinsics, use_mad_filtering)
            track_loss = track_loss * track_loss_weight
        if use_floor_loss:
            # transform to world space xyz: b x f x h x w x 3
            xyz = transform_cam2world(
                homogenize_points(surfaces),  # b x f x h x w x 4
                rearrange(extrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 4 x 4
            )[..., :3]
            floor_loss = compute_floor_loss(xyz, obj_segs, batch, depths) * floor_loss_weight

        if optimize_depth_scales:
            depth_scale_prior_loss = torch.square(log_depth_scales).mean() * depth_scale_prior_loss_weight

        loss = flow_loss + track_loss + floor_loss + depth_scale_prior_loss

        if i % log_every == 0:
            logger.info(
                f"\nIter {i} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f} | "
                f"Flow Loss: {flow_loss.mean().item():.6f} | "
                f"Track Loss: {track_loss.mean().item():.6f} | "
                + (f"Floor Loss: {floor_loss.mean().item():.6f} | " if use_floor_loss else "")
                + (
                    f"Depth Scale Prior Loss: {depth_scale_prior_loss.mean().item():.6f} | "
                    if optimize_depth_scales
                    else ""
                )
                + (f"Loss: {loss.mean().item():.6f}")
            )

        if (loss.item() > prev_loss * 5 or torch.isnan(loss).any()) and i > 2:  # loss is exploding
            logger.warning(f"Loss exploded from {prev_loss:.6f} to {loss.item():.6f}. Ignoring update.")
            raise ValueError("Loss exploded")

        loss.backward()
        prev_loss = loss.item()
        optimizer.step()
        scheduler.step()

    # -----------------------------------------------------------------------------------------------
    # Convert dtype to float32
    # -----------------------------------------------------------------------------------------------
    aria_traj_T_9d = aria_traj_T_9d.detach().float()
    log_depth_scales = log_depth_scales.detach().float()
    flows.forward = flows.forward.detach().float()
    flows.backward = flows.backward.detach().float()
    flows.forward_mask = flows.forward_mask.detach().float()
    flows.backward_mask = flows.backward_mask.detach().float()
    depths.depths = depths.depths.detach().float()
    depths.masks = depths.masks.detach().float()
    for track in tracks:
        track.xy = track.xy.detach().float()
    batch.videos = batch.videos.detach().float()
    batch.masks = batch.masks.detach().float()
    batch.intrinsics = batch.intrinsics.detach().float()
    batch.extrinsics = batch.extrinsics.detach().float() if batch.extrinsics is not None else None
    obj_segs.masks = obj_segs.masks.detach().float()

    aria_traj_T = T_9d_to_16d(aria_traj_T_9d)
    return aria_traj_T, log_depth_scales


def motion_reconstruction_optim(
    *,
    motion_prior: MotionPrior,
    aria_traj_T: torch.Tensor,
    use_guidance: bool,
    obj_segs: ObjectMasks,
    batch: Batch,
    log_depth_scales: torch.Tensor,
    depths: Depths,
    masks: torch.Tensor,
):
    if not use_guidance:
        smpl_params, aria_traj_T, motion = motion_prior.sample_motion_2(aria_traj_T)
    else:
        pc = None
        from model.loss import canonicalize_aria_traj_T_v1

        # This is not needed for conditioning (since it will be centered anyway) but needed for traj guidance loss.
        logger.info("Canonicalizing aria_traj_T")

        aria_traj_T = canonicalize_aria_traj_T_v1(batch, log_depth_scales, depths, obj_segs, aria_traj_T)

        smpl_params, aria_traj_T, motion = motion_prior.sample_motion_with_guide(aria_traj_T, pc=pc)

    return aria_traj_T, smpl_params


def main():
    seed_everything(42)
    cfg = get_cfg()
    print(cfg.dump())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert cfg.output_path is not None, "output_path must be set"
    assert cfg.exp_name is not None, "exp_name must be set"
    os.makedirs(f"{cfg.output_path}/{cfg.exp_name}", exist_ok=True)
    stage_number = cfg.optim.stage_number

    # -----------------------------------------------------------------------------------------------
    # Some checks
    # -----------------------------------------------------------------------------------------------
    if has_results(cfg, stage_number) and not cfg.overwrite:
        logger.warning(f"Results already saved for stage {stage_number}. Skipping...")
        return

    # -----------------------------------------------------------------------------------------------
    # Load inputs and precompute stuff
    # -----------------------------------------------------------------------------------------------
    save_hparams(cfg)
    batch: Batch = prepare_batch(cfg.inputs.frames_dir, cfg.inputs.masks_dir, cfg.inputs.crop).to(device)
    logger.info(f"Loaded {batch}")

    flows: Flows = compute_flows(batch, cfg)
    depths: Depths = compute_depths(batch, cfg)
    depths.depths = torch.clamp(depths.depths, min=1e-6)
    tracks: Sequence[Tracks] = compute_tracks(batch, cfg)
    obj_segs: ObjectMasks = compute_segmentation(batch, cfg)
    motion_prior: MotionPrior = get_motion_prior(cfg).to(device)

    masks = compute_masks(batch, depths, obj_segs, cfg.optim.remove_moving_objects)  # b x f x h x w
    tracks = update_track_visibility(tracks, masks)

    if stage_number > 1:
        aria_traj_T, log_depth_scales, smpl_params = load_results(stage_number - 1, cfg)
    else:
        aria_traj_T, log_depth_scales, smpl_params = None, None, None

    # -----------------------------------------------------------------------------------------------
    # Odd stages: scene reconstruction
    # -----------------------------------------------------------------------------------------------
    if stage_number % 2 == 1:
        seed_everything(cfg.seed)
        aria_traj_T, log_depth_scales = scene_reconstruction_optim(
            batch=batch,
            flows=flows,
            depths=depths,
            tracks=tracks,
            masks=masks,
            obj_segs=obj_segs,
            aria_traj_T=aria_traj_T,
            log_depth_scales=log_depth_scales,
            optimize_aria_traj_T=cfg.optim.optimize_aria_traj_T,
            optimize_depth_scales=cfg.optim.optimize_depth_scales,
            depth_scale_prior_loss_weight=cfg.optim.depth_scale_prior_loss_weight,
            use_floor_loss=cfg.optim.use_floor_loss,
            floor_loss_weight=cfg.optim.floor_loss_weight,
            dtype={"float64": torch.float64, "float32": torch.float32}[cfg.optim.dtype],
            lr=cfg.optim.lr,
            num_iters=cfg.optim.num_iters,
            log_every=cfg.optim.log_every,
            use_mad_filtering=cfg.optim.use_mad_filtering,
            track_loss_after=cfg.optim.track_loss_after,
            track_loss_weight=cfg.optim.track_loss_weight,
            stage_number=stage_number,
        )

    # -----------------------------------------------------------------------------------------------
    # Even stages: motion reconstruction
    # -----------------------------------------------------------------------------------------------
    else:
        seed_everything(cfg.seed)
        aria_traj_T, smpl_params = motion_reconstruction_optim(
            motion_prior=motion_prior,
            aria_traj_T=aria_traj_T,
            log_depth_scales=log_depth_scales,
            depths=depths,
            batch=batch,
            masks=masks,
            use_guidance=cfg.optim.use_guidance,
            obj_segs=obj_segs,
        )

    save_results(stage_number, cfg, aria_traj_T, log_depth_scales, smpl_params)


if __name__ == "__main__":
    main()
