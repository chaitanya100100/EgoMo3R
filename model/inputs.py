import os
import torch
import numpy as np
from loguru import logger
from PIL import Image
from torchvision.transforms import ToTensor
from dataclasses import dataclass
import json
from torch import Tensor


@dataclass
class Batch:
    videos: Tensor  # b x f x 3 x h x w
    masks: Tensor | None = None  # b x f x h x w
    extrinsics: Tensor | None = None  # b x f x 4 x 4
    intrinsics: Tensor | None = None  # b x f x 3 x 3

    def __repr__(self):
        return f"Batch(videos={self.videos.shape}, masks={self.masks.shape if self.masks is not None else None})"

    def to(self, device_or_dtype):
        self.videos = self.videos.to(device_or_dtype)
        if self.masks is not None:
            self.masks = self.masks.to(device_or_dtype)
        if self.extrinsics is not None:
            self.extrinsics = self.extrinsics.to(device_or_dtype)
        if self.intrinsics is not None:
            self.intrinsics = self.intrinsics.to(device_or_dtype)
        return self

    def cpu(self):
        return self.to("cpu")

    def cuda(self):
        return self.to("cuda")


def aria_extrinsics_rotation_correction(T, direction="ccw"):
    # T: ... x 4 x 4
    if isinstance(T, np.ndarray):
        T = torch.from_numpy(T)
        is_numpy = True
    else:
        is_numpy = False

    if direction == "ccw":
        Rz = torch.tensor([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    elif direction == "cw":
        Rz = torch.tensor([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    else:
        raise ValueError("direction must be 'ccw' or 'cw'")

    Rz = Rz.to(T.dtype).to(T.device)

    # Apply rotation on the left (camera frame change)
    T_new = Rz @ T

    if is_numpy:
        T_new = T_new.numpy()
    return T_new


# Frames and masks may be given either as a directory of images or as a single
# video file with one of these extensions.
VIDEO_SUFFIXES = (".mp4", ".mkv", ".mov", ".avi", ".webm")


def load_images_from_directory(images_root, max_num_images=None):
    image_names = os.listdir(images_root)
    image_names.sort()
    if max_num_images is not None:
        image_names = image_names[:max_num_images]
    images = [Image.open(os.path.join(images_root, fn)) for fn in image_names]

    tsfm = ToTensor()
    images = [tsfm(image) for image in images]
    images = torch.stack(images)
    return images, image_names


def load_images_from_video(video_path, max_num_images=None):
    """Decode every frame of a video into an f x c x h x w tensor in [0, 1].

    Returns (images, None): a video carries no per-frame filenames, so there are
    no names to cross-check against.
    """
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise ImportError(f"Reading {video_path} needs PyAV: pip install av") from e

    tsfm = ToTensor()
    images = []
    with av.open(str(video_path)) as container:
        for frame in container.decode(video=0):
            images.append(tsfm(frame.to_image()))
            if max_num_images is not None and len(images) >= max_num_images:
                break

    assert len(images) > 0, f"No frames decoded from {video_path}"
    return torch.stack(images), None


def load_frames(path, max_num_images=None):
    """Load a frame sequence from a directory of images or from a video file."""
    path = str(path).rstrip("/")
    if path.lower().endswith(VIDEO_SUFFIXES):
        return load_images_from_video(path, max_num_images)
    return load_images_from_directory(path, max_num_images)


def load_aria_extrinsics(extrinsics_path, num_frames):
    with open(extrinsics_path) as f:
        ego_extri = json.load(f)
    ego_extri = {int(k): v for k, v in ego_extri.items()}
    fidxs = list(ego_extri.keys())
    fidxs.sort()
    extrinsics = torch.tensor([ego_extri[fidx] for fidx in fidxs]).float()
    extrinsics = extrinsics[::3]  # downsample to 10 fps
    if num_frames is not None:
        extrinsics = extrinsics[:num_frames]  # truncate to num_frames
    extrinsics = torch.nn.functional.pad(extrinsics, (0, 0, 0, 1), mode="constant", value=0)
    extrinsics[..., -1, -1] = 1

    extrinsics = aria_extrinsics_rotation_correction(extrinsics)
    return extrinsics


def load_aria_intrinsics(intrinsics_path, num_frames, crop):
    assert intrinsics_path == "aria"
    intrinsics = torch.tensor(
        [
            [150.0 / 512, 0.0, 255.5 / 512],
            [0.0, 150.0 / 512, 255.5 / 512],
            [0.0, 0.0, 1.0],
        ]
    ).float()
    if crop:
        intrinsics = torch.tensor(
            [
                [150.0 / 384, 0.0, 191.5 / 384],
                [0.0, 150.0 / 384, 191.5 / 384],
                [0.0, 0.0, 1.0],
            ]
        ).float()
    intrinsics = intrinsics[None].expand((num_frames, 3, 3))
    return intrinsics


def prepare_batch(frames_dir, masks_dir, crop, extrinsics_path=None, intrinsics_path="aria", max_num_images=None):
    frames, frame_names = load_frames(frames_dir, max_num_images)
    if masks_dir is not None:
        masks, mask_names = load_frames(masks_dir, max_num_images)
        if frame_names is not None and mask_names is not None:
            assert all(a == b for a, b in zip(frame_names, mask_names)), "Frame and mask names do not match"
        assert len(masks) == len(frames), f"Got {len(frames)} frames but {len(masks)} masks"
        masks = (masks > 0.5).float()
        # Masks are single-channel from an image directory and three identical
        # channels from a video, so take the first channel either way.
        masks = masks[:, 0]

    # if frames.shape[0] > 80:
    #     logger.error("REDUCING IMAGE SIZE")
    #     frames = frames[..., ::2, ::2]
    #     if masks is not None:
    #         masks = masks[..., ::2, ::2]

    if crop:
        frames = frames[:, :, 64:-64, 64:-64]
        if masks_dir is not None:
            masks = masks[:, 64:-64, 64:-64]

    num_frames = frames.shape[0]
    if extrinsics_path is not None:
        extrinsics = load_aria_extrinsics(extrinsics_path, num_frames)
    else:
        extrinsics = None

    if intrinsics_path is not None:
        intrinsics = load_aria_intrinsics(intrinsics_path, num_frames, crop)
    else:
        intrinsics = None

    frames = frames[None]
    masks = masks[None]
    if extrinsics is not None:
        extrinsics = extrinsics[None]
    if intrinsics is not None:
        intrinsics = intrinsics[None]

    return Batch(videos=frames, masks=masks, extrinsics=extrinsics, intrinsics=intrinsics)
