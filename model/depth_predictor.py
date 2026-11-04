from dataclasses import dataclass


import torch
from tqdm import trange
from functools import partial
from moge.model import import_model_class_by_version
from utils.disk_cache import make_cache
from model.inputs import Batch


@dataclass
class Depths:
    """Container for depth predictions and masks"""

    depths: torch.Tensor  # b x f x h x w
    masks: torch.Tensor  # b x f x h x w


class DepthPredictor(torch.nn.Module):
    """Unified depth prediction class supporting multiple algorithms"""

    def __init__(self, name, model_name, max_batch_size, show_progress_bar):
        super().__init__()
        self.name = name
        self.model_name = model_name
        self.max_batch_size = max_batch_size
        self.show_progress_bar = show_progress_bar

        # Initialize Moge model if needed
        if name == "moge":

            version = "v2" if "moge-2" in model_name else "v1"

            model = import_model_class_by_version(version).from_pretrained(model_name)
            model.eval()
            # convert_to_buffer(model, persistent=False)
            self.model = model
        else:
            raise ValueError(f"Unknown depth predictor: {name}")

    def _predict_moge(self, videos, intrinsics):
        """Predict depth using Moge model"""
        batch_size, num_frames, channels, height, width = videos.shape

        # Reshape to combine batch and time dimensions: (batch * frame, 3, height, width)
        videos_reshaped = videos.view(batch_size * num_frames, channels, height, width)

        # if intrinsics is not None:
        #     # do not use width because intrinsics are already normalized
        #     fov_x = get_fov_x_from_intrinsic_matrix(intrinsics.view(-1, 3, 3))
        #     # assert all same
        #     assert torch.allclose(fov_x, fov_x[0], atol=1e-6)
        #     fov_x = fov_x[0].item()
        # else:
        #     fov_x = None
        fov_x = None

        # Batched inference
        all_depths = []
        all_masks = []
        with torch.inference_mode():
            for i in trange(
                0,
                videos_reshaped.shape[0],
                self.max_batch_size,
                desc="Moge depth inference",
                disable=not self.show_progress_bar,
            ):
                batch_videos = videos_reshaped[i : i + self.max_batch_size]
                outputs = self.model.infer(batch_videos, fov_x=fov_x)
                depth = outputs.get("depth")
                mask = outputs.get("mask")
                all_depths.append(depth)
                all_masks.append(mask)

        depth = torch.cat(all_depths, dim=0)
        mask = torch.cat(all_masks, dim=0).float()
        # masks already have 0 for inf depth values
        depth = torch.where(depth.isinf(), torch.zeros_like(depth), depth)

        # Reshape back to (batch, frame, height, width)
        depth_video = depth.view(batch_size, num_frames, height, width)
        mask_video = mask.view(batch_size, num_frames, height, width)

        return Depths(depth_video, mask_video)

    def forward(self, videos, intrinsics=None):
        """
        Predict depth for video frames

        Args:
            videos: Input video tensor of shape B x T x 3 x H x W

        Returns:
            Depths object containing depth and mask tensors
        """
        if self.name == "moge":
            return self._predict_moge(videos, intrinsics)
        else:
            raise ValueError(f"Unknown depth predictor: {self.name}")


def compute_depths(batch: Batch, cfg):
    """Compute depths for videos with caching"""
    device = batch.videos.device

    model_name = {
        "moge2": "Ruicheng/moge-2-vitl-normal",
        "moge1": "Ruicheng/moge-vitl",
    }[cfg.depth_predictor]
    kwargs = dict(
        name="moge",
        model_name=model_name,
        max_batch_size=2,
        show_progress_bar=True,
    )
    depth_predictor = DepthPredictor(**kwargs).to(device)

    disk_cache = make_cache(f"{cfg.output_path}/depths")
    cache_key = ("depth", depth_predictor.name, depth_predictor.model_name)
    return disk_cache(
        cache_key,
        lambda: depth_predictor.forward(batch.videos, batch.intrinsics),
    )
