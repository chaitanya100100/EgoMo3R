from loguru import logger
import torch
from utils.geometry import rot_trans_to_matrix
from model.inputs import Batch
from model.depth_predictor import Depths
from model.segmentor import ObjectMasks


"""
Frame switching utilities.

The aria trajectory is compatible with motion prior where X is left, Y is up, and Z is forward.
But it is NOT a valid camera extrinsics to use for projection. This frame switching converts the
trajectory to valid camera extrinsics. It is ugly but works.
"""


def frame_switch_traj(A):
    Rz = torch.tensor([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]).float()
    Rz = Rz.to(A.dtype).to(A.device)
    A = Rz @ A @ Rz
    return A


def frame_switch(A):
    Rz = torch.tensor([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]).float()
    Rz = Rz.to(A.dtype).to(A.device)
    A = Rz @ A
    return A


def frame_switch_verts(v):
    Rz = torch.tensor([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]).float()
    Rz = Rz.to(v.dtype).to(v.device)
    v = torch.einsum("ij,...j->...i", Rz[:3, :3], v)
    return v


def frame_switch_smpl_params(smpl_params, smpl):
    Rz = torch.tensor([[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]).float()
    Rz = Rz.to(smpl_params["global_orient"].dtype).to(smpl_params["global_orient"].device)

    body_root_offset = smpl.forward(betas=smpl_params["betas"]).joints[:, 0]  # T x 3
    global_T = rot_trans_to_matrix(smpl_params["global_orient"], smpl_params["transl"] + body_root_offset)  # T x 4 x 4
    global_T = Rz @ global_T
    smpl_params["global_orient"] = global_T[:, :3, :3]
    smpl_params["transl"] = global_T[:, :3, 3] - body_root_offset
    return smpl_params


def align_aria_traj_input_to_motion_preds(aria_traj_T_pred, aria_traj_T_input):
    A, _, _, _ = estimate_homogeneous_transform_diff(aria_traj_T_pred, aria_traj_T_input)
    aria_traj_T_input = A @ aria_traj_T_input
    return aria_traj_T_input


def estimate_homogeneous_transform_diff(X, Y):
    """
    Differentiable estimate of A (4x4) such that A @ Y_t ≈ X_t for t=0..T-1.
    """
    assert X.shape == Y.shape and X.shape[1:] == (4, 4)
    device = X.device
    dtype = X.dtype
    T = X.shape[0]

    # Extract rotations and translations
    R_x = X[:, :3, :3]  # (T, 3, 3)
    t_x = X[:, :3, 3]  # (T, 3)
    R_y = Y[:, :3, :3]
    t_y = Y[:, :3, 3]

    # Compute S = sum_i R_x[i] @ R_y[i].T
    S = torch.bmm(R_x, R_y.transpose(1, 2)).sum(dim=0)  # This is sum(R_x @ R_y.T)

    # SVD (differentiable)
    U, _, Vt = torch.linalg.svd(S)

    # Enforce right-handed rotation (det +1) in a differentiable way
    det_uv = torch.det(U @ Vt)
    # Smooth sign correction
    correction = torch.diag(torch.tensor([1.0, 1.0, torch.sign(det_uv)], device=device, dtype=dtype))
    R = U @ correction @ Vt

    # Translation
    p = (t_x - (R @ t_y.T).T).mean(dim=0)

    # Compose homogeneous A
    A = torch.eye(4, device=device, dtype=dtype)
    A[:3, :3] = R
    A[:3, 3] = p

    # Mean residual
    residuals = X - torch.bmm(A.expand(T, -1, -1), Y)
    mean_residual = residuals.norm(dim=(1, 2)).mean()

    return A, R, p, mean_residual


def get_sliding_loss(kp3d, ret_debug_info=False):
    assert kp3d.ndim == 3
    fid_l, fid_r = 10, 11
    heightfactor = 0.025
    velfactor = 0.02

    vel_l = kp3d[1:, fid_l] - kp3d[:-1, fid_l]
    vel_l = vel_l.square().sum(-1)
    vel_l = torch.cat([vel_l[:1], vel_l], dim=0)

    vel_r = kp3d[1:, fid_r] - kp3d[:-1, fid_r]
    vel_r = vel_r.square().sum(-1)
    vel_r = torch.cat([vel_r[:1], vel_r], dim=0)

    height_l_ground = (kp3d[:, fid_l, 2] < heightfactor).float()
    height_r_ground = (kp3d[:, fid_r, 2] < heightfactor).float()
    vel_l_ground = (vel_l < velfactor).float()
    vel_r_ground = (vel_r < velfactor).float()

    # loss = vel_l_ground * height_l_ground * vel_l + vel_r_ground * height_r_ground * vel_r
    loss = vel_l_ground * height_l_ground * vel_l + vel_r_ground * height_r_ground * vel_r
    loss = loss.sum()
    if ret_debug_info:
        return loss, vel_l_ground, vel_r_ground, height_l_ground, height_r_ground, vel_l, vel_r
    return loss


def get_trajectory_loss(aria_traj_T_pred, aria_traj_T_input):
    T = aria_traj_T_pred.shape[0]
    device = aria_traj_T_pred.device
    dtype = aria_traj_T_pred.dtype

    rot_diff = aria_traj_T_pred[..., :3, :3] @ aria_traj_T_input[..., :3, :3].inverse()
    eye = torch.eye(3, device=device, dtype=dtype)[None].repeat(T, 1, 1)
    rot_loss = (rot_diff - eye).square().sum()

    trans_loss = (aria_traj_T_pred[..., :3, 3] - aria_traj_T_input[..., :3, 3]).square().sum()

    return rot_loss + trans_loss


def erode(image, kernel_size: int | tuple[int, int]):
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    device, dtype = image.device, image.dtype
    padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    kernel = torch.ones((1, 1, *kernel_size), dtype=torch.float32, device=image.device)
    eroded_image = torch.nn.functional.conv2d(image.float(), kernel, padding=padding, stride=1)
    eroded_image = torch.where(
        eroded_image == (kernel_size[0] * kernel_size[1]),
        torch.tensor(1.0, device=device),
        torch.tensor(0.0, device=device),
    )
    return eroded_image.to(dtype)


def compute_masks(batch: Batch, depths: Depths, obj_segs: ObjectMasks, remove_moving_objects: bool):
    masks = depths.masks * batch.masks  # b x f x h x w

    if not remove_moving_objects:
        logger.warning("Not removing moving objects masks")
        return masks

    logger.warning(f"Removing moving objects masks.")
    class_names = ["person", "basketball", "football"]
    class_names = ["sky"]
    for i in range(batch.videos.shape[0]):
        for class_name in class_names:
            if class_name in obj_segs.class_names[i]:
                idx = obj_segs.class_names[i].index(class_name)
                masks[i] = masks[i] * (1 - obj_segs.masks[i, :, idx])

    b, f, h, w = masks.shape
    masks = masks.reshape(b * f, 1, h, w)
    masks = erode(masks, kernel_size=5)
    masks = masks.reshape(b, f, h, w)
    return masks


def get_sparse_valid_scene_points(xyz, batch, masks, extrinsics, voxel_size=0.025):
    # xyz: b x f x h x w x 3
    # masks: b x f x h x w

    assert xyz.shape[0] == 1
    assert masks.shape[0] == 1

    xyz = xyz.reshape(-1, 3)  # p x 3
    masks = masks.reshape(-1)  # p
    xyz = xyz[masks > 0.1]

    # Quantize coordinates
    coords = torch.floor(xyz / voxel_size)

    # Compute integer hash for each voxel
    # Big primes help reduce collisions
    hashes = coords[:, 0] * 73856093 + coords[:, 1] * 19349663 + coords[:, 2] * 83492791

    # unique voxel coordinates and first index per voxel
    hashes_unique, inverse_indices = torch.unique(hashes, return_inverse=True)
    unique_indices = torch.unique(inverse_indices)

    xyz = xyz[unique_indices]  # p x 3

    # Now pick points that near near to extrinsics
    locations = extrinsics[..., :3, 3].reshape(-1, 3).clone()  # f x 3
    locations[:, 2] = locations[:, 2] - 0.8  # go to roughly pelvis level
    dists = torch.cdist(locations, xyz)  # f x p
    num_points = min(100000, xyz.shape[0])
    _, idx = torch.topk(dists, k=num_points, dim=1, largest=False)
    xyz = xyz[idx]  # t x m x 3

    return xyz
