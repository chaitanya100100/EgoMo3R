from functools import partial
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from tqdm import tqdm

from model.projection import sample_image_grid
from utils.disk_cache import make_cache
from utils.torch_utils import convert_to_buffer
from model.inputs import Batch


@dataclass
class Flows:
    """Container for forward and backward flow predictions and masks"""

    forward: torch.Tensor  # b x (f-1) x h x w x 2
    backward: torch.Tensor  # b x (f-1) x h x w x 2
    forward_mask: torch.Tensor  # b x (f-1) x h x w
    backward_mask: torch.Tensor  # b x (f-1) x h x w


def _split_videos(videos):
    """Split video into source and target frames"""
    b, f, _, _, _ = videos.shape
    return (
        rearrange(videos[:, :-1], "b f c h w -> (b f) c h w"),
        rearrange(videos[:, 1:], "b f c h w -> (b f) c h w"),
        b,
        f,
    )


class FlowPredictor(torch.nn.Module):
    """Unified optical flow prediction class supporting multiple algorithms"""

    def __init__(self, name, num_flow_updates, max_batch_size, show_progress_bar):
        super().__init__()
        self.name = name
        self.num_flow_updates = num_flow_updates
        self.max_batch_size = max_batch_size
        self.show_progress_bar = show_progress_bar

        # Initialize RAFT model if needed
        if name == "raft":
            raft = raft_large(weights=Raft_Large_Weights.DEFAULT)
            convert_to_buffer(raft, persistent=False)
            self.raft = raft
        else:
            raise ValueError(f"Unknown flow predictor: {name}")

    def _predict_raft(self, videos):
        """Predict optical flow using RAFT model"""
        source, target, b, f = _split_videos(videos)

        # RAFT seems to be unhappy with large batch sizes.
        bar = partial(tqdm, desc="Computing RAFT flow") if self.show_progress_bar else lambda x: x
        flow = [
            self.raft(
                source_chunk * 2 - 1,
                target_chunk * 2 - 1,
                num_flow_updates=self.num_flow_updates,
            )[-1]
            for source_chunk, target_chunk in zip(
                bar(source.split(self.max_batch_size)),
                target.split(self.max_batch_size),
            )
        ]
        flow = torch.cat(flow)

        # Normalize the optical flow.
        _, _, h, w = source.shape
        wh = torch.tensor((w, h), dtype=torch.float32, device=flow.device)
        return rearrange(flow, "(b f) xy h w -> b f h w xy", b=b, f=f - 1) / wh

    def forward(self, videos):
        """
        Predict optical flow between consecutive frames

        Args:
            videos: Input video tensor of shape B x T x 3 x H x W

        Returns:
            Flow tensor of shape B x (T-1) x H x W x 2
        """
        if self.name == "raft":
            return self._predict_raft(videos)
        else:
            raise ValueError(f"Unknown flow predictor: {self.name}")

    def rescale_flow(self, flow, shape):
        """
        Rescale flow tensor to new dimensions

        Args:
            flow: Flow tensor of shape B x T x H x W x 2
            shape: Target (height, width) tuple

        Returns:
            Rescaled flow tensor of shape B x T x H_new x W_new x 2
        """
        b, f, _, _, _ = flow.shape
        flow = rearrange(flow, "b f h w xy -> (b f) xy h w")
        flow = F.interpolate(flow, shape, mode="bilinear", align_corners=False)
        return rearrange(flow, "(b f) xy h w -> b f h w xy", b=b, f=f)

    def rescale_mask(self, mask, shape):
        """
        Rescale mask tensor to new dimensions

        Args:
            mask: Mask tensor of shape B x T x H x W
            shape: Target (height, width) tuple

        Returns:
            Rescaled mask tensor of shape B x T x H_new x W_new
        """
        b, f, _, _ = mask.shape
        flow = rearrange(mask, "b f h w -> (b f) () h w")
        flow = F.interpolate(flow, shape, mode="bilinear", align_corners=False)
        return rearrange(flow, "(b f) () h w -> b f h w", b=b, f=f)

    def compute_consistency_mask(self, videos, flow):
        """
        Compute consistency mask based on pixel differences

        Args:
            videos: Video tensor of shape B x T x 3 x H x W
            flow: Flow tensor of shape B x (T-1) x H x W x 2

        Returns:
            Consistency mask of shape B x (T-1) x H x W
        """
        source, target, b, f = _split_videos(videos)

        # Sample a target pixel for each source pixel.
        _, _, h, w = source.shape
        source_xy, _ = sample_image_grid((h, w), source.device)
        target_xy = source_xy + rearrange(flow, "b f h w xy -> (b f) h w xy")
        target_pixels = F.grid_sample(
            target,
            target_xy * 2 - 1,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        # Map pixel color differences to mask weights.
        deltas = (source - target_pixels).abs().max(dim=1).values
        return rearrange((1 - deltas) ** 8, "(b f) h w -> b f h w", b=b, f=f - 1)

    def compute_bidirectional_flow(self, videos, flow_shape):
        """
        Compute both forward and backward optical flow

        Args:
            batch: Video tensor of shape B x T x 3 x H x W
            flow_shape: Target flow dimensions (height, width)

        Returns:
            Flows object containing forward/backward flows and masks
        """
        forward = self.forward(videos)
        forward_mask = self.compute_consistency_mask(videos, forward)
        forward = self.rescale_flow(forward, flow_shape)
        forward_mask = self.rescale_mask(forward_mask, flow_shape)

        backward_videos = videos.flip(dims=(1,))

        backward = self.forward(backward_videos)
        backward_mask = self.compute_consistency_mask(backward_videos, backward)
        backward = self.rescale_flow(backward, flow_shape)
        backward_mask = self.rescale_mask(backward_mask, flow_shape)

        backward = backward.flip(dims=(1,))
        backward_mask = backward_mask.flip(dims=(1,))

        return Flows(forward, backward, forward_mask, backward_mask)


def compute_flows(batch: Batch, cfg):
    """Compute flows for videos with caching"""
    device = batch.videos.device

    kwargs = dict(
        name="raft",
        num_flow_updates=32,
        max_batch_size=8,
        show_progress_bar=True,
    )
    flow_predictor = FlowPredictor(**kwargs).to(device)
    flow_shape = tuple(batch.videos.shape[-2:])

    disk_cache = make_cache(f"{cfg.output_path}/flows")
    cache_key = ("flow", flow_predictor.name, flow_predictor.num_flow_updates)
    return disk_cache(
        cache_key,
        lambda: flow_predictor.compute_bidirectional_flow(batch.videos, flow_shape),
    )
