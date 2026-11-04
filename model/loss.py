import torch
from typing import Sequence
from model.inputs import Batch
from model.flow_predictor import Flows
from model.track_predictor import Tracks
from model.depth_predictor import Depths
from model.projection import unproject, align_surfaces_both_flows, transform_cam2world
from model.projection import compute_forward_flow, compute_backward_flow, compute_track_flow
from model.projection import compute_track_flow_sampled
from model.projection import sample_image_grid, align_surfaces_backward_flow, earlier, later, align_surfaces_with_tracks
import torch.nn.functional as F
from utils import rotation_conversions as rc
from einops import rearrange
from functools import lru_cache
from loguru import logger


# The dense track loss costs O(T^2 * P) memory per track set, so sequences longer than
# this fall back to the sampled track loss below.
LONG_SEQUENCE_NUM_FRAMES = 80
TRACK_LOSS_NUM_SAMPLES = 20000


@lru_cache(maxsize=None)
def log_once(message):
    logger.warning(message)


def vector_huber_loss(a, b, delta=0.01):
    # a, b: ... x 2
    squared = (a - b).square().sum(-1)
    # sqrt has an infinite derivative at 0 while the Huber derivative there is 0,
    # so an exactly-zero residual gives a finite loss but a 0 * inf = NaN
    # gradient, which then spreads through the whole sum. Clamping just below the
    # smallest normal value makes clamp absorb the gradient at that point instead
    # and leaves every residual above it bit-identical.
    squared = squared.clamp(min=torch.finfo(squared.dtype).tiny)
    vec_diff_norm = squared.sqrt()
    return F.huber_loss(vec_diff_norm, torch.zeros_like(vec_diff_norm), reduction="none", delta=delta)


def mad_filtering(loss, mask):
    # apply mad filtering on last dim
    # loss: ... x p
    # mask: ... x p float 0-1
    median = torch.nanmedian(loss.masked_fill(mask < 0.1, float("nan")), dim=-1, keepdim=True).values
    mad = torch.nanmedian((loss - median).abs().masked_fill(mask < 0.1, float("nan")), dim=-1, keepdim=True).values
    threshold = 4.0
    # filtered_mask = ((loss - median).abs() < threshold * mad).to(mask.dtype) * mask
    filtered_mask = (loss < median + threshold * mad).to(mask.dtype) * mask
    loss = loss * filtered_mask
    return loss, filtered_mask


def compute_flow_loss(flows: Flows, surfaces, extrinsics, intrinsics, masks, use_mad_filtering):
    _, _, h, w, _ = flows.forward.shape
    device = flows.forward.device
    xy, _ = sample_image_grid((h, w), device)

    # Compute a loss based on forward flow.
    xy_flowed_forward = compute_forward_flow(surfaces, extrinsics, intrinsics)
    forward_loss = vector_huber_loss(xy_flowed_forward - xy, flows.forward)
    forward_loss = forward_loss * flows.forward_mask

    xy_flowed_backward = compute_backward_flow(surfaces, extrinsics, intrinsics)
    backward_loss = vector_huber_loss(xy_flowed_backward - xy, flows.backward)
    backward_loss = backward_loss * flows.backward_mask

    loss = (forward_loss + backward_loss) * (earlier(masks) * later(masks))

    # loss: b x f x h x w
    if use_mad_filtering:
        loss = loss.flatten(-2, -1)  # b x f x p
        mask_flow = (earlier(masks) * later(masks)).flatten(-2, -1)  # b x f x p
        loss, _ = mad_filtering(loss, mask_flow)

    return loss.mean()


def compute_track_loss(tracks: Sequence[Tracks], surfaces, extrinsics, intrinsics, use_mad_filtering):

    if surfaces.shape[1] > LONG_SEQUENCE_NUM_FRAMES:
        log_once(
            f"Sequence has {surfaces.shape[1]} frames (> {LONG_SEQUENCE_NUM_FRAMES}). "
            f"Using the sampled track loss ({TRACK_LOSS_NUM_SAMPLES} samples per track set)."
        )
        return compute_track_loss_sampled(tracks, surfaces, extrinsics, intrinsics, use_mad_filtering)

    _, _, h, w, _ = surfaces.shape

    loss_sum = 0
    valid_sum = 0
    num_samples = 2000
    # num_samples = -1  # use all samples

    for one_tracks in tracks:
        # one_tracks: Tracks
        _, f, _, _ = one_tracks.xy.shape
        s = one_tracks.start_frame

        # xy_target: b x fs x ft x p x 2
        # visibility: b x fs x ft x p
        xy_target, visibility = compute_track_flow(
            surfaces[:, s : s + f],
            extrinsics[:, s : s + f],
            intrinsics[:, s : s + f],
            one_tracks,
        )
        xy_target_gt = rearrange(one_tracks.xy, "b ft p xy -> b () ft p xy")

        loss = vector_huber_loss(xy_target, xy_target_gt)  # b x fs x ft x p
        loss = loss * visibility

        # random sampling
        if num_samples > 0:
            loss = loss.view(loss.shape[0], -1)
            visibility = visibility.view(visibility.shape[0], -1)
            indices = torch.randint(0, loss.shape[-1], (num_samples,), dtype=torch.int64, device=loss.device)
            loss = loss[..., indices]
            visibility = visibility[..., indices]

        if use_mad_filtering:
            loss, visibility = mad_filtering(loss, visibility)

        # q = torch.quantile(loss, 0.75, dim=-1, keepdim=True)  # b x fs x ft x 1
        # visibility = (loss < q).float() * visibility
        # loss = loss * visibility

        loss_sum = loss_sum + loss.sum()
        valid_sum = valid_sum + visibility.sum()

    return loss_sum / (valid_sum or 1)


def get_visible_track_pairs(one_tracks: Tracks):
    """Enumerate the (source frame, target frame, point) triples worth supervising.

    The dense track loss builds all T x T x P triples and then samples from them, but
    only the triples where the point is visible in both frames contribute to the loss.
    That fraction shrinks as the sequence gets longer (~30% at 80 frames, ~0.2% at 240),
    so uniform sampling over all triples degenerates on long sequences. Here we sample
    from the visible triples instead, which supervises the same set of pairs the dense
    loss does, but without wasting samples.

    The result only depends on the (fixed) tracks, so it is computed once and cached on
    the Tracks object. The dynamic part of the visibility test (whether the reprojection
    lands inside the target frame) still happens every iteration in
    compute_track_flow_sampled.

    Returns:
        n x 3 (source frame, target frame, point index of each visible triple)
    """
    pairs = getattr(one_tracks, "_visible_pairs", None)
    if pairs is None:
        b, _, _, _ = one_tracks.xy.shape
        assert b == 1, "Sampled track loss assumes a batch size of 1"

        visible = one_tracks.visibility[0]  # f x p
        in_frame = (one_tracks.xy[0] >= 0).all(dim=-1) & (one_tracks.xy[0] < 1).all(dim=-1)  # f x p

        # Same static conditions the dense path applies: the point must be visible in
        # both frames, and its source observation must lie inside the source frame.
        pairs = ((visible & in_frame)[:, None, :] & visible[None, :, :]).nonzero()  # n x 3
        one_tracks._visible_pairs = pairs
    return pairs


def compute_track_loss_sampled(
    tracks: Sequence[Tracks],
    surfaces,
    extrinsics,
    intrinsics,
    use_mad_filtering,
    num_samples=TRACK_LOSS_NUM_SAMPLES,
):
    """Memory-light version of compute_track_loss for long sequences.

    compute_track_loss materializes a b x fs x ft x p tensor per track set and samples
    from it afterwards, which needs O(T^2 * P) memory (~5 GB per track set at 240
    frames, times one track set per 8 frames, all held until backward). This version
    draws the samples first and only reprojects those, so the cost is O(num_samples).
    """
    loss_sum = 0
    valid_sum = 0

    for one_tracks in tracks:
        # one_tracks: Tracks
        _, f, _, _ = one_tracks.xy.shape
        s = one_tracks.start_frame

        pairs = get_visible_track_pairs(one_tracks)  # n x 3
        if pairs.shape[0] == 0:
            continue

        rows = torch.randint(0, pairs.shape[0], (num_samples,), dtype=torch.int64, device=pairs.device)
        fs, ft, p = pairs[rows].unbind(-1)

        # xy_target: b x n x 2
        # visibility: b x n
        xy_target, visibility = compute_track_flow_sampled(
            surfaces[:, s : s + f],
            extrinsics[:, s : s + f],
            intrinsics[:, s : s + f],
            one_tracks,
            fs,
            ft,
            p,
        )
        xy_target_gt = one_tracks.xy[:, ft, p]

        loss = vector_huber_loss(xy_target, xy_target_gt)  # b x n
        loss = loss * visibility

        if use_mad_filtering:
            loss, visibility = mad_filtering(loss, visibility)

        loss_sum = loss_sum + loss.sum()
        valid_sum = valid_sum + visibility.sum()

    return loss_sum / (valid_sum or 1)


def trajectory_loss(A, B):
    # A: ... x 4 x 4
    # B: ... x 4 x 4
    A_rot6d = rc.matrix_to_rotation_6d(A[..., :3, :3])
    B_rot6d = rc.matrix_to_rotation_6d(B[..., :3, :3])
    rot6d_loss = (A_rot6d - B_rot6d).square().sum(-1)
    trans_loss = (A[..., :3, 3] - B[..., :3, 3]).square().sum(-1)
    return rot6d_loss + trans_loss


def compute_flow_extrinsics_loss(flows: Flows, surfaces, extrinsics, masks):
    _, _, h, w, _ = surfaces.shape
    device = surfaces.device
    indices = torch.randint(0, h * w, (1000,), dtype=torch.int64, device=device)
    indices = None
    flow_extrinsics = align_surfaces_backward_flow(surfaces, flows.backward, later(masks) * earlier(masks), indices)

    loss = trajectory_loss(flow_extrinsics, extrinsics)
    return loss.mean()


def compute_track_extrinsics_loss(tracks: Sequence[Tracks], surfaces, extrinsics):
    loss_sum = 0
    weight_sum = 0
    for one_tracks in tracks:
        track_extrinsics = align_surfaces_with_tracks(surfaces, one_tracks.xy, one_tracks.visibility)
        loss = trajectory_loss(track_extrinsics, extrinsics)  # b x f

        weight = one_tracks.visibility.sum(-1)  # b x f
        loss_sum = loss_sum + loss * weight
        weight_sum = weight_sum + weight

    final_loss = loss_sum / weight_sum.clamp(min=1)
    return final_loss.mean()


def compute_floor_loss(xyz, obj_segs, batch, depths):
    # xyz: b x f x h x w x 3
    # obj_segs.masks: b x f x n x h x w
    # obj_segs.classes: b x n

    loss_sum = 0
    valid_sum = 0
    for i in range(xyz.shape[0]):
        floor_z = xyz[i, :, :, :, 2]
        if "floor" in obj_segs.class_names[i]:
            idx = obj_segs.class_names[i].index("floor")
            floor_mask = obj_segs.masks[i, :, idx] * batch.masks[i] * depths.masks[i]  # f x h x w
        else:
            floor_mask = torch.zeros_like(batch.masks[i])

        # loss_i = vector_huber_loss(floor_z[..., None], torch.zeros_like(floor_z[..., None]))
        loss_i = F.huber_loss(floor_z, torch.zeros_like(floor_z), reduction="none", delta=0.01)
        loss_i = loss_i * floor_mask

        loss_sum = loss_sum + loss_i.sum()
        valid_sum = valid_sum + floor_mask.sum()
    return loss_sum / (valid_sum or 1)


def get_floor_mask(xyz, obj_segs, batch, depths):
    # xyz: b x f x h x w x 3
    # obj_segs.masks: b x f x n x h x w
    # obj_segs.classes: b x n
    floor_mask = torch.zeros_like(batch.masks)
    for i in range(xyz.shape[0]):
        if "floor" in obj_segs.class_names[i]:
            idx = obj_segs.class_names[i].index("floor")
            floor_mask[i] = floor_mask[i] + obj_segs.masks[i, :, idx] * batch.masks[i] * depths.masks[i]
    return floor_mask


def get_plane_to_z0_transform(points):
    """
    Calculates the 4x4 matrix to transform points so their best-fit plane is z=0.
    """
    if points.shape[0] == 0:
        logger.warning("No points to compute plane to z0 transform")
        return torch.eye(4, device=points.device, dtype=points.dtype)
    # 1. Get the plane parameters
    centroid = torch.mean(points, dim=0)
    centered = points - centroid

    # This avoids the OOM by making the SVD operation constant time/memory
    # Cov = (X^T @ X) / (N - 1)
    cov = (centered.T @ centered) / (points.shape[0] - 1)

    # SVD on a 3x3 matrix is nearly instantaneous
    _, _, V = torch.linalg.svd(cov)

    normal = V[-1, :]  # The normal vector (unit length)

    # Ensure the normal points roughly "upward" (toward +z)
    if normal[2] < 0:
        normal = -normal

    # 2. Define the target z-axis
    z_target = torch.tensor([0.0, 0.0, 1.0], device=points.device, dtype=points.dtype)

    # 3. Calculate Rotation Matrix (R) to align normal with z_target
    # v is the rotation axis, c is the cosine of the angle
    v = torch.linalg.cross(normal, z_target)
    s = torch.linalg.norm(v)
    c = torch.dot(normal, z_target)  # Corrected from torch.linalg.dot

    # Handle the case where normal is already aligned with z_target
    if s < 1e-6:
        # If normal is [0,0,1], R is Identity. If [0,0,-1], R is 180-deg flip.
        R = torch.eye(3, device=points.device, dtype=points.dtype)
        if c < 0:
            # 180 degree rotation around X axis to flip Z
            R[1, 1], R[2, 2] = -1, -1
    else:
        # Skew-symmetric cross-product matrix of v
        vx = torch.tensor(
            [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], device=points.device, dtype=points.dtype
        )

        # Rodrigues' rotation formula
        R = torch.eye(3, device=points.device, dtype=points.dtype) + vx + (vx @ vx) * ((1 - c) / (s**2))

    # 4. Build the 4x4 Homogeneous Matrix
    # T = [ R | -R @ centroid ]
    T = torch.eye(4, device=points.device, dtype=points.dtype)
    T[:3, :3] = R
    T[:3, 3] = -R @ centroid

    return T


from modiff.dataset.canonicalization import rotation_to_make_this_forward, rot_trans_to_matrix
from model.utils import frame_switch_traj
from model.projection import homogenize_points


def canonicalize_aria_traj_T_v1(batch, log_depth_scales, depths, obj_segs, aria_traj_T):
    b, f, _, h, w = batch.videos.shape
    assert b == 1, "batch size must be 1"
    device = batch.videos.device
    dtype = batch.videos.dtype

    # Get world frame points
    extrinsics = frame_switch_traj(aria_traj_T)
    # depth_scales = torch.exp(log_depth_scales)[..., None, None]  # b x f x 1 x 1
    depth_scales = torch.nn.functional.interpolate(
        log_depth_scales, size=(h, w), mode="bilinear", align_corners=False
    ).exp()  # b x f x h x w
    surfaces = unproject(
        sample_image_grid((h, w), device=device, dtype=dtype)[0],  # h x w x 2
        depths.depths * depth_scales,  # b x f x h x w
        rearrange(batch.intrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 3 x 3
    )  # b x f x h x w x 3
    xyz = transform_cam2world(
        homogenize_points(surfaces),  # b x f x h x w x 4
        rearrange(extrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 4 x 4
    )[..., :3]

    # Find floor points
    floor_mask = get_floor_mask(xyz, obj_segs, batch, depths)  # b x f x h x w
    floor_points = xyz[floor_mask > 0.5]  # n x 3

    # Get a transform to make the floor plane z=0. After applying this, the floor plane is z=0.
    T = get_plane_to_z0_transform(floor_points)  # 4 x 4
    extrinsics = T @ extrinsics
    aria_traj_T = frame_switch_traj(extrinsics)

    # Now canonicalize it consistent with what motion prior expects.
    tsfm_rot = rotation_to_make_this_forward(aria_traj_T[0, 0, :3, :3])  # 3 x 3
    tsfm_trans = aria_traj_T[0, 0, :3, 3] * torch.tensor([-1.0, -1, 0]).to(aria_traj_T.device)  # 3 , z is up
    tsfm_trans = (tsfm_rot @ tsfm_trans[:, None])[:, 0]  # 3
    tsfm_T = rot_trans_to_matrix(tsfm_rot, tsfm_trans)  # 4 x 4
    aria_traj_T = tsfm_T @ aria_traj_T

    # # Visualize the result
    # extrinsics = frame_switch_traj(aria_traj_T)
    # xyz = transform_cam2world(
    #     homogenize_points(surfaces),  # b x f x h x w x 4
    #     rearrange(extrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 4 x 4
    # )[..., :3]
    # from utils.pc_viewer_general import PointCloudViewer

    # viewer = PointCloudViewer()
    # points = xyz[0][:, ::2, ::2]
    # colors = batch.videos[0].permute(0, 2, 3, 1)[:, ::2, ::2]
    # viewer.add_point_cloud("xyz", points, colors=colors)
    # viewer.add_camera("extrinsics", extrinsics[0])
    # viewer.add_trajectory("T", T[None])
    # viewer.add_trajectory("T_inv", torch.linalg.inv(T)[None])
    # viewer.run()
    return aria_traj_T


def closed_form_extrinsics_with_flow(batch: Batch, flows: Flows, depths: Depths, log_depth_scales: torch.Tensor):
    b, f, _, h, w = batch.videos.shape
    device = batch.videos.device
    dtype = batch.videos.dtype
    depth_scales = torch.nn.functional.interpolate(
        log_depth_scales, size=(h, w), mode="bilinear", align_corners=False
    ).exp()  # b x f x h x w
    # Camera space points
    surfaces = unproject(
        sample_image_grid((h, w), device=device, dtype=dtype)[0],  # h x w x 2
        depths.depths * depth_scales,  # b x f x h x w
        rearrange(batch.intrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 3 x 3
    )  # b x f x h x w x 3

    # extrinsics = align_surfaces_backward_flow(surfaces, flows.backward, flows.backward_mask, None)
    # extrinsics = align_surfaces_forward_flow(surfaces, flows.forward, flows.forward_mask, None)
    extrinsics = align_surfaces_both_flows(
        surfaces, flows.forward, flows.forward_mask, flows.backward, flows.backward_mask, None
    )

    if False:
        from model.projection import homogenize_points

        # transform to world space # b x f x h x w x 3
        xyz = transform_cam2world(
            homogenize_points(surfaces),  # b x f x h x w x 4
            rearrange(extrinsics, f"b f i j -> b f () () i j"),  # b x f x 1 x 1 x 4 x 4
        )[..., :3]
        xyz = xyz[0][:, ::2, ::2, :]
        xyz_colors = batch.videos[0].permute(0, 2, 3, 1)  # f x h x w x 3
        xyz_colors = xyz_colors[:, ::2, ::2, :]

        from utils.pc_viewer_general import PointCloudViewer

        viewer = PointCloudViewer()
        viewer.add_point_cloud("xyz", xyz, colors=xyz_colors)
        viewer.add_trajectory("extrinsics", extrinsics[0])
        viewer.run()
    return extrinsics
