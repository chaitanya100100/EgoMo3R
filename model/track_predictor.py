from dataclasses import dataclass
from pathlib import Path
from loguru import logger

import torch
from tqdm import trange
import torch.nn.functional as F
from einops import rearrange

from model.inputs import Batch
from utils.disk_cache import make_cache
from utils.torch_utils import convert_to_buffer


@dataclass
class Tracks:
    """Container for track predictions and visibility"""

    xy: torch.Tensor  # b x f x n x 2 (track coordinates)
    visibility: torch.Tensor  # b x f x n (track visibility)
    start_frame: int  # First frame in track sequence
    query_frame: int  # Query frame used to generate sequence


class TrackPredictor(torch.nn.Module):
    """Unified tracking prediction class supporting multiple algorithms"""

    def __init__(self, name, grid_size, similarity_threshold=0.2, interval=8, radius=20):
        super().__init__()
        self.name = name
        self.grid_size = grid_size
        self.similarity_threshold = similarity_threshold
        self.interval = interval
        self.radius = radius

        # Initialize CoTracker model if needed
        if name == "cotracker3":
            tracker = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
        elif name == "cotracker":
            tracker = torch.hub.load("facebookresearch/co-tracker:v1.0", "cotracker_w8")
        else:
            raise ValueError(f"Unknown track predictor: {name}")
        convert_to_buffer(tracker, persistent=False)
        self.tracker = tracker

    def _predict_cotracker(self, videos, query_frame, masks=None):
        """Predict tracks using CoTracker model"""
        if masks is not None:
            masks = masks[:, [query_frame]]  # b x 1 x h x w
            # print(masks.shape)
        # xy, visibility = self.tracker(
        #     videos * 255,
        #     grid_size=self.grid_size,
        #     grid_query_frame=query_frame,
        #     backward_tracking=True,
        #     segm_mask=masks,
        # )
        grid_size = self.grid_size
        # if videos.shape[1] > 80:
        #     grid_size = 25
        #     logger.warning("REDUCING GRID SIZE IN TRACKER")
        xy, visibility = self.tracker._compute_sparse_tracks(
            videos * 255,
            queries=None,
            grid_size=grid_size,
            grid_query_frame=query_frame,
            backward_tracking=True,
            segm_mask=masks,
            add_support_grid=False,
        )

        # Normalize the coordinates.
        b, f, _, h, w = videos.shape
        wh = torch.tensor((w, h), dtype=torch.float32, device=videos.device)
        xy = xy / wh

        # # Filter visibility based on RGB values.
        # rgb = F.grid_sample(
        #     rearrange(videos, "b f c h w -> (b f) c h w"),
        #     rearrange(2 * xy - 1, "b f p xy -> (b f) p () xy"),
        #     mode="bilinear",
        #     padding_mode="zeros",
        #     align_corners=False,
        # )
        # rgb = rearrange(rgb, "(b f) c p () -> b f p c", b=b, f=f)
        # rgb_delta = (rgb[:, [query_frame]] - rgb).abs().norm(dim=-1)
        # visibility = visibility & (rgb_delta < self.similarity_threshold)

        return Tracks(xy, visibility, 0, query_frame)

    def forward(self, videos, query_frame, masks=None):
        """
        Predict tracks for video frames

        Args:
            videos: Input video tensor of shape b x f x 3 x h x w
            query_frame: Frame index to use as query for tracking

        Returns:
            Tracks object containing track coordinates and visibility
        """
        if self.name == "cotracker" or self.name == "cotracker3":
            return self._predict_cotracker(videos, query_frame, masks)
        else:
            raise ValueError(f"Unknown track predictor: {self.name}")

    def generate_video_tracks(self, videos):
        """Generate tracks for video segments"""
        segment_tracks = []
        interval = self.interval
        radius = self.radius

        _, f, _, _, _ = videos.shape
        for start_frame in trange(0, f, interval, desc="Computing tracks"):
            # Retrieve the video segment we want to compute tracks for.
            end_frame = min(f, start_frame + radius)
            middle_frame = (start_frame + end_frame) // 2

            segment = videos[:, start_frame:end_frame]

            # Compute tracks on the segment, then mark the tracks with the segment's
            # starting frame so that they can be matched to the segment.
            tracks = self.forward(segment, middle_frame - start_frame)
            tracks.start_frame = start_frame
            tracks.query_frame += start_frame
            segment_tracks.append(tracks)

        return segment_tracks

    def generate_video_tracks_2(self, videos, masks=None):
        """Generate tracks for video segments"""

        _, f, _, _, _ = videos.shape
        tracks = []
        for query_frame in trange(0, f, self.interval, desc="Computing tracks"):
            track = self.forward(videos, query_frame, masks)
            tracks.append(track)
        return tracks


def compute_tracks(batch: Batch, cfg):
    """Compute tracks for videos with caching"""
    device = batch.videos.device
    track_predictor = TrackPredictor(name=cfg.point_tracker, grid_size=35, interval=8).to(device)

    disk_cache = make_cache(f"{cfg.output_path}/tracks")
    cache_key = (
        "track",
        track_predictor.name,
        track_predictor.grid_size,
    )

    return disk_cache(
        cache_key,
        lambda: track_predictor.generate_video_tracks_2(batch.videos, batch.masks),
    )


def update_track_visibility(track, masks):
    # track.xy : b x f x p x 2
    # track.visibility : b x f x p
    # masks : b x f x h x w
    if isinstance(track, list):
        return [update_track_visibility(t, masks) for t in track]

    b, f, n, _ = track.xy.shape
    _, _, h, w = masks.shape

    # # erode masks
    # masks = rearrange(masks, "b f h w -> (b f) () h w")
    # masks = -F.max_pool2d(-masks, kernel_size=11, stride=1, padding=5)
    # masks = rearrange(masks, "(b f) () h w -> b f h w", b=b, f=f)

    track_masks = F.grid_sample(
        rearrange(masks, "b f h w -> (b f) () h w"),
        rearrange(track.xy * 2 - 1, "b f p xy -> (b f) p () xy"),
        mode="nearest",
        padding_mode="zeros",
        align_corners=False,
    )
    track_masks = rearrange(track_masks, "(b f) () p () -> b f p", b=b, f=f)
    track.visibility = track.visibility & (track_masks > 0.5)
    return track
