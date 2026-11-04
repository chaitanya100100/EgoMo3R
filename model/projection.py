import torch
import torch.nn.functional as F
from einops import einsum, rearrange

from .procrustes import align_rigid


def homogenize_points(points):
    """Convert batched points (xyz) to (xyz1).

    Args:
        points: ... x 3 (xyz coordinates)

    Returns:
        ... x 4 (homogeneous coordinates xyz1)
    """
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)


def homogenize_vectors(vectors):
    """Convert batched vectors (xyz) to (xyz0).

    Args:
        vectors: ... x 3 (xyz vectors)

    Returns:
        ... x 4 (homogeneous vectors xyz0)
    """
    return torch.cat([vectors, torch.zeros_like(vectors[..., :1])], dim=-1)


def transform_rigid(homogeneous_coordinates, transformation):
    """Apply a rigid-body transformation to points or vectors.

    Args:
        homogeneous_coordinates: ... x 4 (homogeneous coordinates)
        transformation: ... x 4 x 4 (transformation matrix)

    Returns:
        ... x 4 (transformed homogeneous coordinates)
    """
    return einsum(transformation, homogeneous_coordinates, "... i j, ... j -> ... i")


def transform_cam2world(homogeneous_coordinates, extrinsics):
    """Transform points from 3D camera coordinates to 3D world coordinates.

    Args:
        homogeneous_coordinates: ... x 4 (homogeneous coordinates in camera space)
        extrinsics: ... x 4 x 4 (camera-to-world transformation)

    Returns:
        ... x 4 (homogeneous coordinates in world space)
    """
    return transform_rigid(homogeneous_coordinates, extrinsics)


def transform_world2cam(homogeneous_coordinates, extrinsics):
    """Transform points from 3D world coordinates to 3D camera coordinates.

    Args:
        homogeneous_coordinates: ... x 4 (homogeneous coordinates in world space)
        extrinsics: ... x 4 x 4 (camera-to-world transformation)

    Returns:
        ... x 4 (homogeneous coordinates in camera space)
    """
    return transform_rigid(homogeneous_coordinates, extrinsics.inverse())


def project_camera_space(points, intrinsics, epsilon=1e-5, infinity=1e8):
    """Project 3D points in camera space to 2D image coordinates.

    Args:
        points: ... x 3 (xyz coordinates in camera space)
        intrinsics: ... x 3 x 3 (camera intrinsics matrix)
        epsilon: Small value to avoid division by zero
        infinity: Large value for points at infinity

    Returns:
        ... x 2 (xy image coordinates)
    """
    # Guard the division pole. Adding epsilon only moves the pole from z == 0 to
    # z == -epsilon, so a point landing there still divides by zero; nan_to_num
    # then repairs the forward pass but NOT the backward, where the division
    # evaluates 0 * inf = NaN and poisons the gradient. Clamping the magnitude
    # while keeping the sign removes the pole outright and leaves the quotient
    # bit-identical wherever |z + epsilon| >= epsilon, which is everywhere the
    # projection is meaningful.
    denominator = points[..., -1:] + epsilon
    sign = torch.where(denominator < 0, -1.0, 1.0)
    denominator = sign * denominator.abs().clamp(min=epsilon)
    points = points / denominator
    points = points.nan_to_num(posinf=infinity, neginf=-infinity)
    points = einsum(intrinsics, points, "... i j, ... j -> ... i")
    return points[..., :-1]


def project(points, extrinsics, intrinsics, epsilon=1e-5):
    """Project 3D world points to 2D image coordinates.

    Args:
        points: ... x 3 (xyz coordinates in world space)
        extrinsics: ... x 4 x 4 (camera-to-world transformation)
        intrinsics: ... x 3 x 3 (camera intrinsics matrix)
        epsilon: Small value to avoid division by zero

    Returns:
        tuple: (xy_coords, in_front_mask)
            - xy_coords: ... x 2 (xy image coordinates)
            - in_front_mask: ... (boolean mask for points in front of camera)
    """
    points = homogenize_points(points)
    points = transform_world2cam(points, extrinsics)[..., :-1]
    in_front_of_camera = points[..., -1] >= 0
    return project_camera_space(points, intrinsics, epsilon=epsilon), in_front_of_camera


def unproject(coordinates, z, intrinsics):
    """Unproject 2D camera coordinates with the given Z values.

    Args:
        coordinates: ... x 2 (xy image coordinates)
        z: ... (depth values)
        intrinsics: ... x 3 x 3 (camera intrinsics matrix)

    Returns:
        ... x 3 (xyz coordinates in camera space)
    """

    # Apply the inverse intrinsics to the coordinates.
    coordinates = homogenize_points(coordinates)
    ray_directions = einsum(intrinsics.inverse(), coordinates, "... i j, ... j -> ... i")

    # Apply the supplied depth values.
    return ray_directions * z[..., None]


def sample_image_grid(shape, device=torch.device("cpu"), dtype=torch.float32):
    """Get normalized (range 0 to 1) coordinates and integer indices for an image.

    Args:
        shape: tuple of image dimensions (e.g., (H, W) for 2D)
        device: torch device for tensor creation

    Returns:
        tuple: (coordinates, indices)
            - coordinates: H x W x 2 (normalized xy coordinates 0-1)
            - indices: H x W x 2 (integer ij indices)
    """

    # Each entry is a pixel-wise integer coordinate. In the 2D case, each entry is a
    # (row, col) coordinate.
    indices = [torch.arange(length, device=device, dtype=dtype) for length in shape]
    stacked_indices = torch.stack(torch.meshgrid(*indices, indexing="ij"), dim=-1)

    # Each entry is a floating-point coordinate in the range (0, 1). In the 2D case,
    # each entry is an (x, y) coordinate.
    coordinates = [(idx + 0.5) / length for idx, length in zip(indices, shape)]
    coordinates = reversed(coordinates)
    coordinates = torch.stack(torch.meshgrid(*coordinates, indexing="xy"), dim=-1)

    return coordinates, stacked_indices


def reproject_points(xyz, relative_transformations, intrinsics, return_in_front_of_camera=False):
    """Transform the input points using the provided relative transformations, then
    project them using the provided intrinsics. After transformation, the points are
    assumed to be in camera space.

    Args:
        xyz: ... x 3 (xyz coordinates)
        relative_transformations: ... x 4 x 4 (relative transformation matrices)
        intrinsics: ... x 3 x 3 (camera intrinsics matrices)

    Returns:
        ... x 2 (reprojected xy coordinates)
    """

    # Transform the 3D locations into the target view's camera space.
    xyz = einsum(
        relative_transformations,
        homogenize_points(xyz),
        "... i j, ... j -> ... i",
    )[..., :3]

    if return_in_front_of_camera:
        return project_camera_space(xyz, intrinsics), xyz[..., -1] >= 0

    # Project the 3D locations in the target view's camera space.
    return project_camera_space(xyz, intrinsics)


# Given data with leading (batch, frame) dimensions, these helper functions select the
# earlier and later set of frames, respectively.
earlier = lambda x: x[:, :-1]  # noqa
later = lambda x: x[:, 1:]  # noqa


def compute_forward_flow(surfaces, extrinsics, intrinsics):
    """Return the positions of all surface points with forward optical flow applied.

    Args:
        surfaces: ... x T x H x W x 3 (3D surface points)
        extrinsics: ... x T x 4 x 4 (camera-to-world transformations)
        intrinsics: ... x T x 3 x 3 (camera intrinsics)

    Returns:
        ... x (T-1) x H x W x 2 (forward flow xy coordinates)
    """

    # Since the poses are camera-to-world and transformations are applied right to
    # left, this can be understood as follows: First, transform from the earlier
    # frame's camera space to world space. Then, transform from world space into the
    # later frame's camera space.
    forward_transformation = later(extrinsics).inverse() @ earlier(extrinsics)

    singletons = " ".join(["()"] * (surfaces.ndim - 3))
    pattern = f"b f i j -> b f {singletons} i j"
    return reproject_points(
        earlier(surfaces),
        rearrange(forward_transformation, pattern),
        rearrange(later(intrinsics), pattern),
    )


def compute_backward_flow(surfaces, extrinsics, intrinsics):
    """Return the positions of all surface points with backward optical flow applied.

    Args:
        surfaces: ... x T x H x W x 3 (3D surface points)
        extrinsics: ... x T x 4 x 4 (camera-to-world transformations)
        intrinsics: ... x T x 3 x 3 (camera intrinsics)

    Returns:
        ... x (T-1) x H x W x 2 (backward flow xy coordinates)
    """

    # Since the poses are camera-to-world and transformations are applied right to
    # left, this can be understood as follows: First, transform from the later
    # frame's camera space to world space. Then, transform from world space into the
    # earlier frame's camera space.
    backward_transformation = earlier(extrinsics).inverse() @ later(extrinsics)

    singletons = " ".join(["()"] * (surfaces.ndim - 3))
    pattern = f"b f i j -> b f {singletons} i j"
    return reproject_points(
        later(surfaces),
        rearrange(backward_transformation, pattern),
        rearrange(earlier(intrinsics), pattern),
    )


def get_extrinsics(inverse_relative_transformations):
    """Convert the inverse relative transformations from ModelOutput to extrinsics.
    Each inverse relative transformation transforms points from frame {i + 1}'s
    camera space to frame i's camera space. Since our extrinsics are in
    camera-to-world format, this means that expressed in terms of camera poses, each
    inverse relative transformation is (P_i^-1 @ P_{i + 1}). If we assume that P_0
    is I (the identity pose), we can thus extract camera poses as follows:

    P_n = (I @ P_1) @ (P_1^-1 @ P_2) @ ... @ (P_{n - 1}^-1 @ P_n)

    This is slightly counterintuitive, since transformations are generally composed
    by right-to-left multiplication.

    Args:
        inverse_relative_transformations: ... x (T-1) x 4 x 4 (inverse relative transformations)

    Returns:
        ... x T x 4 x 4 (camera-to-world extrinsics)
    """
    *batch, step, _, _ = inverse_relative_transformations.shape
    device = inverse_relative_transformations.device
    dtype = inverse_relative_transformations.dtype
    pose = torch.eye(4, dtype=dtype, device=device)
    pose = pose.expand((*batch, 4, 4)).contiguous()
    result = [pose]
    for i in range(step):
        pose = pose @ inverse_relative_transformations[..., i, :, :]
        result.append(pose)
    return torch.stack(result, dim=-3)


def align_surfaces_backward_flow(surfaces, backward_flows, backward_weights, indices, ret_earlier_later_xyz=False):
    """Align surfaces using Procrustes alignment based on backward flow.

    Args:
        surfaces: ... x T x H x W x 3 (3D surface points)
        backward_flows: ... x (T-1) x H x W x 2 (backward optical flow)
        backward_weights: ... x (T-1) x H x W (confidence weights)
        indices: N (indices of pixels to use for alignment)

    Returns:
        ... x T x 4 x 4 (aligned camera-to-world extrinsics)
    """
    b, f, h, w, _ = surfaces.shape

    # Convert the depth maps into camera-space 3D surfaces (b, f, h, w, xyz).
    xy, _ = sample_image_grid((h, w), device=surfaces.device)

    # Subsample the surfaces to select points for Procrustes alignment. Select the later
    # points from the surfaces using the provided indices.
    xyz_later = rearrange(later(surfaces), "b f h w xyz -> b f (h w) xyz")
    if indices is not None:
        xyz_later = xyz_later[:, :, indices]

    # Flow the grid of XY locations backwards, then select from the flowed XY locations
    # using the provided indices.
    xy_earlier = rearrange(xy + backward_flows, "b f h w xy -> b f (h w) xy")
    if indices is not None:
        xy_earlier = xy_earlier[:, :, indices]

    # Use the earlier XY locations to select from the earlier 3D surfaces.
    xyz_earlier = F.grid_sample(
        rearrange(earlier(surfaces), "b f h w xyz -> (b f) xyz h w"),
        rearrange(xy_earlier * 2 - 1, "b f p xy -> (b f) p () xy"),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    xyz_earlier = rearrange(xyz_earlier, "(b f) xyz p () -> b f p xyz", b=b, f=f - 1)

    # Estimate poses via Procrustes alignment.
    backward_weights = rearrange(backward_weights, "b f h w -> b f (h w)")
    if indices is not None:
        backward_weights = backward_weights[:, :, indices]
    if ret_earlier_later_xyz:
        return xyz_earlier, xyz_later, backward_weights
    inverse_relative_transformations = align_rigid(
        xyz_later,
        xyz_earlier,
        backward_weights,
    )
    extrinsics = get_extrinsics(inverse_relative_transformations)

    return extrinsics


def align_surfaces_forward_flow(surfaces, forward_flows, forward_weights, indices, ret_earlier_later_xyz=False):
    """Align surfaces using Procrustes alignment based on forward flow.

    Args:
        surfaces: ... x T x H x W x 3 (3D surface points)
        forward_flows: ... x (T-1) x H x W x 2 (forward optical flow)
        forward_weights: ... x (T-1) x H x W (confidence weights)
        indices: N (indices of pixels to use for alignment)

    Returns:
        ... x T x 4 x 4 (aligned camera-to-world extrinsics)
    """
    b, f, h, w, _ = surfaces.shape

    # Convert the depth maps into camera-space 3D surfaces (b, f, h, w, xyz).
    xy, _ = sample_image_grid((h, w), device=surfaces.device)

    # Subsample the surfaces to select points for Procrustes alignment. Select the later
    # points from the surfaces using the provided indices.
    xyz_earlier = rearrange(earlier(surfaces), "b f h w xyz -> b f (h w) xyz")
    if indices is not None:
        xyz_earlier = xyz_earlier[:, :, indices]

    # Flow the grid of XY locations backwards, then select from the flowed XY locations
    # using the provided indices.
    xy_later = rearrange(xy + forward_flows, "b f h w xy -> b f (h w) xy")
    if indices is not None:
        xy_later = xy_later[:, :, indices]

    # Use the earlier XY locations to select from the earlier 3D surfaces.
    xyz_later = F.grid_sample(
        rearrange(later(surfaces), "b f h w xyz -> (b f) xyz h w"),
        rearrange(xy_later * 2 - 1, "b f p xy -> (b f) p () xy"),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    xyz_later = rearrange(xyz_later, "(b f) xyz p () -> b f p xyz", b=b, f=f - 1)

    # Estimate poses via Procrustes alignment.
    forward_weights = rearrange(forward_weights, "b f h w -> b f (h w)")
    if indices is not None:
        forward_weights = forward_weights[:, :, indices]
    if ret_earlier_later_xyz:
        return xyz_earlier, xyz_later, forward_weights
    inverse_relative_transformations = align_rigid(
        xyz_later,
        xyz_earlier,
        forward_weights,
    )
    extrinsics = get_extrinsics(inverse_relative_transformations)

    return extrinsics


def align_surfaces_both_flows(surfaces, forward_flows, forward_weights, backward_flows, backward_weights, indices):
    """Align surfaces using Procrustes alignment based on forward flow.

    Args:
        surfaces: ... x T x H x W x 3 (3D surface points)
        forward_flows: ... x (T-1) x H x W x 2 (forward optical flow)
        forward_weights: ... x (T-1) x H x W (confidence weights)
        backward_flows: ... x (T-1) x H x W x 2 (backward optical flow)
        backward_weights: ... x (T-1) x H x W (confidence weights)
        indices: N (indices of pixels to use for alignment)

    Returns:
        ... x T x 4 x 4 (aligned camera-to-world extrinsics)
    """
    f_xyz_earlier, f_xyz_later, f_weights = align_surfaces_forward_flow(
        surfaces, forward_flows, forward_weights, indices, ret_earlier_later_xyz=True
    )
    b_xyz_earlier, b_xyz_later, b_weights = align_surfaces_backward_flow(
        surfaces, backward_flows, backward_weights, indices, ret_earlier_later_xyz=True
    )
    xyz_earlier = torch.cat([f_xyz_earlier, b_xyz_earlier], dim=-2)
    xyz_later = torch.cat([f_xyz_later, b_xyz_later], dim=-2)
    weights = torch.cat([f_weights, b_weights], dim=-1)
    inverse_relative_transformations = align_rigid(xyz_later, xyz_earlier, weights)
    extrinsics = get_extrinsics(inverse_relative_transformations)

    return extrinsics


def align_surfaces_with_tracks(surfaces, xy, visibility):
    """Align surfaces using Procrustes alignment based on backward flow.

    Args:
        surfaces: b x f x h x w x 3 (3D surface points)
        xy: b x f x n x 2 (track xy coordinates)
        visibility: b x f x n (track visibility bool)

    Returns:
        b x f x 4 x 4 (aligned camera-to-world extrinsics)
    """
    b, f, h, w, _ = surfaces.shape

    # Flow the grid of XY locations
    xy_earlier = earlier(xy)  # b x f-1 x n x 2

    # Use the earlier XY locations to select from the earlier 3D surfaces.
    xyz_earlier = F.grid_sample(
        rearrange(earlier(surfaces), "b f h w xyz -> (b f) xyz h w"),
        rearrange(xy_earlier * 2 - 1, "b f p xy -> (b f) p () xy"),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    xyz_earlier = rearrange(xyz_earlier, "(b f) xyz p () -> b f p xyz", b=b, f=f - 1)

    # Now do later
    xy_later = later(xy)  # b x f-1 x n x 2
    xyz_later = F.grid_sample(
        rearrange(later(surfaces), "b f h w xyz -> (b f) xyz h w"),
        rearrange(xy_later * 2 - 1, "b f p xy -> (b f) p () xy"),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    xyz_later = rearrange(xyz_later, "(b f) xyz p () -> b f p xyz", b=b, f=f - 1)

    # Weights
    weights = visibility.float()
    weights = earlier(weights) * later(weights)

    # Estimate poses via Procrustes alignment.
    inverse_relative_transformations = align_rigid(
        xyz_later,
        xyz_earlier,
        weights,
    )
    extrinsics = get_extrinsics(inverse_relative_transformations)

    return extrinsics


def compute_track_flow(surfaces, extrinsics, intrinsics, tracks):
    """Compute optical flow for tracked points across frames.

    Args:
        surfaces: ... x T x H x W x 3 (3D surface points)
        extrinsics: ... x T x 4 x 4 (camera-to-world transformations)
        intrinsics: ... x T x 3 x 3 (camera intrinsics)
        tracks: Tracks object containing tracked points

    Returns:
        tuple: (flow, visibility)
            - flow: ... x T_src x T_tgt x P x 2 (flow coordinates)
            - visibility: ... x T_src x T_tgt x P (visibility mask)
    """
    # Sample the surfaces at the track locations.
    b, f, _, _, _ = surfaces.shape
    xyz = F.grid_sample(
        rearrange(surfaces, "b f h w xyz -> (b f) xyz h w"),
        rearrange(tracks.xy * 2 - 1, "b f p xy -> (b f) () p xy"),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    xyz = rearrange(xyz, "(b f) xy () p -> b f p xy", b=b, f=f)

    # Add singleton dimensions so that everything broadcasts to the following shape:
    # (b = batch, fs = source frame, ft = target frame, p = point)
    xy_source = rearrange(tracks.xy, "b fs p xy -> b fs () p xy")
    xyz_source = rearrange(xyz, "b fs p xyz -> b fs () p xyz")
    extrinsics_source = rearrange(extrinsics, "b fs i j -> b fs () () i j")
    extrinsics_target = rearrange(extrinsics, "b ft i j -> b () ft () i j")
    intrinsics_target = rearrange(intrinsics, "b ft i j -> b () ft () i j")
    visibility_source = rearrange(tracks.visibility, "b fs p -> b fs () p")
    visibility_target = rearrange(tracks.visibility, "b ft p -> b () ft p")

    # Compute flow and visibility.
    xy_target = reproject_points(
        xyz_source,
        extrinsics_target.inverse() @ extrinsics_source,
        intrinsics_target,
        # return_in_front_of_camera=True,
    )
    visibility = visibility_source & visibility_target

    # Filter out points that are not in the frame for either the source or target.
    source_in_frame = (xy_source >= 0).all(dim=-1) & (xy_source < 1).all(dim=-1)
    target_in_frame = (xy_target >= 0).all(dim=-1) & (xy_target < 1).all(dim=-1)
    visibility = visibility & source_in_frame & target_in_frame

    return xy_target, visibility


def compute_track_flow_sampled(surfaces, extrinsics, intrinsics, tracks, fs, ft, p):
    """Sparse counterpart of compute_track_flow.

    compute_track_flow evaluates the dense (source frame x target frame x point) grid,
    which costs O(T^2 * P) memory per track set. This version evaluates only the
    (source frame, target frame, point) triples that are passed in, so the memory cost
    is O(N) instead. Use it for long sequences, where the dense grid does not fit.

    Args:
        surfaces: b x T x H x W x 3 (3D surface points)
        extrinsics: b x T x 4 x 4 (camera-to-world transformations)
        intrinsics: b x T x 3 x 3 (camera intrinsics)
        tracks: Tracks object containing tracked points
        fs: n (source frame index of each triple)
        ft: n (target frame index of each triple)
        p: n (point index of each triple)

    Returns:
        tuple: (flow, visibility)
            - flow: b x n x 2 (flow coordinates)
            - visibility: b x n (visibility mask)
    """
    # Sample the surfaces at the track locations. This stays dense over (T, P) because
    # it is cheap (no T^2 term) and lets the same point be reused by many triples.
    b, f, _, _, _ = surfaces.shape
    xyz = F.grid_sample(
        rearrange(surfaces, "b f h w xyz -> (b f) xyz h w"),
        rearrange(tracks.xy * 2 - 1, "b f p xy -> (b f) () p xy"),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    xyz = rearrange(xyz, "(b f) xy () p -> b f p xy", b=b, f=f)

    # Gather at the requested triples. Everything below is b x n x ..., i.e. the same
    # quantities compute_track_flow broadcasts to b x fs x ft x p, but only where asked.
    xy_source = tracks.xy[:, fs, p]
    xyz_source = xyz[:, fs, p]
    extrinsics_source = extrinsics[:, fs]
    extrinsics_target = extrinsics[:, ft]
    intrinsics_target = intrinsics[:, ft]
    visibility_source = tracks.visibility[:, fs, p]
    visibility_target = tracks.visibility[:, ft, p]

    # Compute flow and visibility.
    xy_target = reproject_points(
        xyz_source,
        extrinsics_target.inverse() @ extrinsics_source,
        intrinsics_target,
    )
    visibility = visibility_source & visibility_target

    # Filter out points that are not in the frame for either the source or target.
    source_in_frame = (xy_source >= 0).all(dim=-1) & (xy_source < 1).all(dim=-1)
    target_in_frame = (xy_target >= 0).all(dim=-1) & (xy_target < 1).all(dim=-1)
    visibility = visibility & source_in_frame & target_in_frame

    return xy_target, visibility
