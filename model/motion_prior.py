import os

import numpy as np
import torch
from loguru import logger

# from VolumetricSMPL import attach_volume

from modiff.module.uem_module import UEM_Module
from modiff.dataset.representation_utils import (
    center_aria_traj,
    repre_to_sequence,
    rot_trans_to_matrix,
    sequence_to_repre,
)
from modiff.dataset.smpl_utils import evaluate_smpl, get_smpl
from modiff.utils import rotation_conversions as rc
from functools import cached_property
from utils.geometry import T_16d_to_9d
from model.utils import align_aria_traj_input_to_motion_preds, get_sliding_loss, get_trajectory_loss


class MotionPrior(torch.nn.Module):

    def __init__(self, motion_prior_path):
        super().__init__()
        assert os.path.exists(f"{motion_prior_path}/last.ckpt"), (
            f"Motion prior checkpoint not found at {motion_prior_path}. Download it into "
            "third_party/motion_diffusion/data as described in Setup in README.md, or point "
            "cfg.motion_prior_path at an existing copy."
        )
        self.model, self.cfg = UEM_Module.from_pretrained(motion_prior_path)
        self.smpl = get_smpl()
        # attach_volume(self.smpl)

        self.max_t = int(self.model.diffusion.num_timesteps * 0.98)
        self.min_t = int(self.model.diffusion.num_timesteps * 0.02)

        # self.sds_weight = self.model.diffusion.snr
        # self.sds_weight = 1 / (1 + self.model.diffusion.snr + 1.0e-8)
        self.sds_weight = self.model.diffusion.snr**0.5

    def sample_motion_2(self, aria_traj_T, cond_fn=None):
        # aria_traj_T: B x T x 4 x 4
        ret_dtype = aria_traj_T.dtype
        aria_traj_T = aria_traj_T.float()

        # extrinsics: B x T x 4 x 4

        # Traj representation
        aria_traj_T_centered = center_aria_traj(aria_traj_T)  # B x T x 4 x 4
        aria_traj_repre = torch.cat(
            [rc.matrix_to_rotation_6d(aria_traj_T_centered[..., :3, :3]), aria_traj_T_centered[..., :3, 3]], dim=-1
        )  # B x T x 9

        with torch.no_grad():
            # motion = self.model.sample({"traj": aria_traj_repre}, 1, cond_scale=1)
            mode = "naive" if aria_traj_repre.shape[1] <= 80 else "multidiffusion"
            logger.warning(f"USING {mode} for sampling")
            motion, _ = self.model.sample_long(aria_traj_repre[0], mode=mode, cond_scale=1)
            motion = motion[None]

            # This works on batch size of 1 without batch dimension
            assert aria_traj_T.shape[0] == 1 and motion.shape[0] == 1
            aria_traj_T_pred, smpl_params, _ = repre_to_sequence(
                self.cfg.DATA.REPRE_TYPE, motion[0], None, self.smpl, None, None
            )
        aria_traj_T = align_aria_traj_input_to_motion_preds(aria_traj_T_pred, aria_traj_T[0])[None]

        motion = motion.to(ret_dtype)
        aria_traj_T = aria_traj_T.to(ret_dtype)
        return smpl_params, aria_traj_T, motion

    def smpl_params_to_motion(self, smpl_params):
        assert smpl_params["global_orient"].ndim == 3
        T = smpl_params["global_orient"].shape[0]
        device = smpl_params["global_orient"].device
        dtype = smpl_params["global_orient"].dtype
        kp3d, _, full_pose = evaluate_smpl(self.smpl, smpl_params)
        dummy_aria_traj_T = torch.eye(4, device=device, dtype=dtype).repeat(T, 1, 1)
        floor_height = 1.0e-6

        motion, _ = sequence_to_repre(
            self.cfg.DATA.REPRE_TYPE, dummy_aria_traj_T, smpl_params, kp3d, floor_height, self.smpl
        )
        return motion[None]  # add batch dim

    def motion_to_smpl_params(self, motion):
        motion = motion.float()
        assert motion.shape[0] == 1
        aria_traj_T_pred, smpl_params, _ = repre_to_sequence(
            self.cfg.DATA.REPRE_TYPE, motion[0], None, self.smpl, None, None
        )
        return smpl_params

    def sample_motion_with_guide(self, aria_traj_T, pc=None):

        def guidance_fn(x, t, p_mean_var, y, **kwargs):
            x_t = x
            x_tm1 = p_mean_var["mean"]
            x_0 = p_mean_var["pred_xstart"]

            x = x_0  # what to use for guidance

            # if t.item() > 20:
            #     return torch.zeros_like(x)

            with torch.enable_grad():
                x = x.detach().clone().requires_grad_(True)  # don't backprop through all the way
                assert x.shape[0] == 1
                x = self.model.normalizer.denormalize(x, None)  # T x D

                aria_traj_T_pred, smpl_params, _ = repre_to_sequence(
                    self.cfg.DATA.REPRE_TYPE, x[0], None, self.smpl, None, None
                )
                kp3d, verts, full_pose = evaluate_smpl(self.smpl, smpl_params)
                # kp3d, verts, full_pose, smpl_output = evaluate_smpl(self.smpl, smpl_params, ret_smpl_output=True)

                sliding_loss = get_sliding_loss(kp3d)
                trajectory_loss = get_trajectory_loss(aria_traj_T_pred, aria_traj_T)
                # pene_loss = torch.tensor(0.0, device=x.device)
                # if pc is not None:
                #     pene_loss = self.smpl.volume.collision_loss(pc, smpl_output)[0].sum()
                #     print(pene_loss)

                loss = sliding_loss + trajectory_loss * 5

                grad = torch.autograd.grad([-loss], [x])[0]
                print(sliding_loss.item(), trajectory_loss.item(), loss.item())

            return grad

        aria_traj_T_centered = center_aria_traj(aria_traj_T)  # B x T x 4 x 4
        aria_traj_repre = torch.cat(
            [rc.matrix_to_rotation_6d(aria_traj_T_centered[..., :3, :3]), aria_traj_T_centered[..., :3, 3]], dim=-1
        )  # B x T x 9

        with torch.no_grad():
            motion = self.model.sample({"traj": aria_traj_repre}, 1, cond_scale=1, cond_fn=guidance_fn)

            # This works on batch size of 1 without batch dimension
            assert aria_traj_T.shape[0] == 1 and motion.shape[0] == 1
            aria_traj_T_pred, smpl_params, _ = repre_to_sequence(
                self.cfg.DATA.REPRE_TYPE, motion[0], None, self.smpl, None, None
            )
        # Why did I not do this? It only rotates the 3d recon stuff again to align with motion.
        # aria_traj_T = align_aria_traj_input_to_motion_preds(aria_traj_T_pred, aria_traj_T[0])[None]

        return smpl_params, aria_traj_T, motion

    def motion_loss(self, motion, aria_traj_T, iter_frac):
        if True:
            trajectory_loss = get_trajectory_loss(aria_traj_T[..., 1:, :, :], aria_traj_T[..., :-1, :, :])
            trajectory_loss = trajectory_loss / 2
            return trajectory_loss
        # motion: B x T x D
        ret_dtype = motion.dtype
        device = motion.device
        motion = motion.float()
        aria_traj_T = aria_traj_T.float()
        B = motion.shape[0]

        # conditioning
        aria_traj_T_centered = center_aria_traj(aria_traj_T)  # B x T x 4 x 4
        aria_traj_repre = torch.cat(
            [rc.matrix_to_rotation_6d(aria_traj_T_centered[..., :3, :3]), aria_traj_T_centered[..., :3, 3]], dim=-1
        )  # B x T x 9
        y = {"traj": aria_traj_repre}
        model_kwargs = {"y": y}
        # model_kwargs = {"y": y, "cond_scale": 2.0, "diffusion": self.model.diffusion}

        # timestep
        max_t = int(self.model.diffusion.num_timesteps * 0.50)
        min_t = int(self.model.diffusion.num_timesteps * 0.02)
        # t = np.random.randint(min_t, max_t + 1)
        t = min_t + int((1 - iter_frac) * (max_t - min_t))
        t = torch.ones(B, device=device, dtype=torch.long) * t

        with torch.no_grad():
            x = self.model.normalizer.normalize(motion.clone().detach(), None)
            x_t = self.model.diffusion.q_sample(x, t)
            x_0_hat = self.model.diffusion.p_sample(self.model.model, x_t, t, model_kwargs=model_kwargs)["pred_xstart"]
            motion_0_hat = self.model.normalizer.denormalize(x_0_hat, None)
            motion_0_hat = motion_0_hat.detach()
            aria_traj_T_hat, smpl_params, _ = repre_to_sequence(
                self.cfg.DATA.REPRE_TYPE, motion_0_hat[0], None, self.smpl, None, None
            )

        assert B == 1
        snr = self.model.diffusion.snr[t.item()]
        weight = np.sqrt(1 + snr**2).item()
        loss = (motion - motion_0_hat).square().mean()

        # enforce trajectory to be similar

        trajectory_loss = get_trajectory_loss(aria_traj_T_hat, aria_traj_T) / aria_traj_T.numel()
        if int(iter_frac * 1000) % 20 == 0:
            print(t.item(), weight, loss.item(), trajectory_loss.item())
        loss = weight * loss
        loss = loss + trajectory_loss * 5
        return loss.to(ret_dtype)


def get_motion_prior(cfg):
    motion_prior = MotionPrior(cfg.motion_prior_path)
    return motion_prior
