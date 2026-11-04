import numpy as np
import torch
import torch.nn.functional as F
from . import rotation_conversions as rc


def get_fov_x_from_intrinsic_matrix(K, image_width=None):

    f_x = K[..., 0, 0]

    if image_width is None:
        c_x = K[..., 0, 2]
        image_width = c_x * 2

    if isinstance(f_x, torch.Tensor):
        fov_x_rad = 2 * torch.atan(image_width / (2 * f_x))
        fov_x_deg = torch.rad2deg(fov_x_rad)
    elif isinstance(f_x, np.ndarray):
        fov_x_rad = 2 * np.arctan(image_width / (2 * f_x))
        fov_x_deg = np.degrees(fov_x_rad)
    else:
        raise ValueError(f"Unknown type: {type(f_x)}")

    return fov_x_deg


def depth_mask_dilation_fill(x, mask, n_iter=10):
    """Dilate the mask and fill the invalid values with the average of valid neighbors."""

    for _ in range(n_iter):
        left_x = F.pad(x[..., :, :-1], (1, 0, 0, 0), mode="replicate")
        left_mask = F.pad(mask[..., :, :-1], (1, 0, 0, 0), mode="constant", value=0)
        right_x = F.pad(x[..., :, 1:], (0, 1, 0, 0), mode="replicate")
        right_mask = F.pad(mask[..., :, 1:], (0, 1, 0, 0), mode="constant", value=0)
        up_x = F.pad(x[..., :-1, :], (0, 0, 1, 0), mode="replicate")
        up_mask = F.pad(mask[..., :-1, :], (0, 0, 1, 0), mode="constant", value=0)
        down_x = F.pad(x[..., 1:, :], (0, 0, 0, 1), mode="replicate")
        down_mask = F.pad(mask[..., 1:, :], (0, 0, 0, 1), mode="constant", value=0)

        sum_x = left_x * left_mask + right_x * right_mask + up_x * up_mask + down_x * down_mask
        sum_mask = left_mask + right_mask + up_mask + down_mask
        avg_x = sum_x / (sum_mask + 1e-6)

        x = torch.where(mask < 0.5, avg_x, x)

    return x


def T_16d_to_9d(T_16d):
    rot6d = rc.matrix_to_rotation_6d(T_16d[..., :3, :3])
    trans = T_16d[..., :3, 3]
    return torch.cat([rot6d, trans], dim=-1)


def rot_trans_to_matrix(rot, trans):
    # rot: ... x 3 x 3
    # trans: ... x 3
    # returns ... x 4 x 4

    shape = list(rot.shape)[:-2]

    # use concate
    T = torch.cat([rot, trans[..., :, None]], dim=-1)  # ... x 3 x 4
    pad = torch.tensor([[0, 0, 0, 1]]).float().to(rot.device)  # 1 x 4
    pad = pad.repeat(*shape, 1, 1)  # ... x 4
    T = torch.cat([T, pad], dim=-2)  # ... x 4 x 4
    return T


def T_9d_to_16d(T_9d):
    rotmat = rc.rotation_6d_to_matrix(T_9d[..., :6])
    trans = T_9d[..., 6:]
    return rot_trans_to_matrix(rotmat, trans)
