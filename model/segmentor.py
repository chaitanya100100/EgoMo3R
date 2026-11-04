import os
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from model.inputs import Batch
from utils.disk_cache import make_cache


@dataclass
class ObjectMasks:
    """Container for object segmentations"""

    masks: torch.Tensor  # b x f x n x h x w
    class_names: List[str]


@torch.no_grad()
def _process_frame_tensor(
    frame_tensor: torch.Tensor,  # (3, H, W) on CPU or GPU, any dtype
    predictor,
    grounding_model,
    processor,
    text_prompt: str,
    device: str,
    box_threshold: float = 0.45,
    text_threshold: float = 0.40,
) -> Optional[Dict[str, object]]:
    """
    Run grounding + segmentation on one frame tensor, return merged per-class masks.
    Returns:
        dict with keys:
            - masks: np.ndarray [num_classes, H, W] (bool)
            - class_names: List[str]
        or None if no detections.
    """
    # --- Prepare image for both models ---
    # Accept (3,H,W) float/uint8 in [0..1] or [0..255]
    if frame_tensor.dim() != 3 or frame_tensor.size(0) != 3:
        raise ValueError(f"Expected tensor of shape (3,H,W), got {tuple(frame_tensor.shape)}")

    # Bring to CPU for PIL/NumPy conversions
    frame_cpu = frame_tensor.detach().to("cpu")

    # Normalize to uint8 for SAM2 (expects HxWx3 uint8)
    f = frame_cpu.float()
    # if values look like [0,1], scale to [0,255]
    if f.max() <= 1.0:
        f = f * 255.0
    img_uint8 = f.clamp(0, 255).byte()  # (3,H,W)
    H, W = img_uint8.shape[1], img_uint8.shape[2]
    np_img = img_uint8.permute(1, 2, 0).contiguous().numpy()  # (H,W,3) uint8

    # For GroundingDINO, use a PIL.Image (RGB)
    pil_img = Image.fromarray(np_img, mode="RGB")

    # --- Predict boxes with GroundingDINO ---
    inputs = processor(images=pil_img, text=text_prompt, return_tensors="pt").to(device)
    outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold, target_sizes=[(H, W)]
    )

    if len(results[0]["boxes"]) == 0:
        return None

    input_boxes = results[0]["boxes"].detach().to("cpu").numpy()  # [N,4] (xyxy in pixels)
    class_names: List[str] = results[0]["labels"]

    # --- Segment with SAM2 given boxes ---
    predictor.set_image(np_img)  # SAM2 takes HxWx3 uint8 RGB
    masks, scores, _ = predictor.predict(point_coords=None, point_labels=None, box=input_boxes, multimask_output=False)
    # masks: [N, 1, H, W] or [N, H, W]
    if masks.ndim == 4:
        masks = masks.squeeze(1)  # [N,H,W]
    masks = masks.astype(bool)

    # --- Merge instances into per-class masks ---
    unique_classes = sorted(set(class_names))
    merged = []
    for cname in unique_classes:
        inds = [i for i, n in enumerate(class_names) if n == cname]
        merged_mask = np.any(masks[inds], axis=0) if len(inds) > 0 else np.zeros((H, W), dtype=bool)
        merged.append(merged_mask)
    merged_masks = np.stack(merged, axis=0)  # [num_classes, H, W] bool

    return {"masks": merged_masks, "class_names": unique_classes}


@torch.no_grad()
def segment_video(
    video: torch.Tensor,  # (T, 3, H, W) tensor
    text_prompt: str = "floor. person. countertop. table. basketball. football.",
    grounding_model_id: str = "IDEA-Research/grounding-dino-base",
    sam2_checkpoint_path: str = None,
    sam2_model_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    force_cpu: bool = False,
    box_threshold: float = 0.45,
    text_threshold: float = 0.40,
) -> Dict[str, object]:
    """
    Segments an RGB video tensor (T × 3 × H × W) into per-class masks.

    Returns:
        {
            "masks": torch.BoolTensor [T, C, H, W],  # aligned per-class masks across time
            "class_names": List[str],               # length C
        }
    """
    # ------------------------------------------------------------
    # handle batched input
    if video.dim() == 5:
        masks, class_names = [], []
        for v in video:
            out = segment_video(
                v,
                text_prompt,
                grounding_model_id,
                sam2_checkpoint_path,
                sam2_model_config,
                force_cpu,
                box_threshold,
                text_threshold,
            )
            masks.append(out.masks)
            class_names.append(out.class_names)
        masks = torch.stack(masks)
        return ObjectMasks(masks=masks, class_names=class_names)
    # ------------------------------------------------------------

    if video.dim() != 4 or video.size(1) != 3:
        raise ValueError(f"Expected video tensor of shape (T,3,H,W), got {tuple(video.shape)}")

    assert sam2_checkpoint_path is not None, "sam2_checkpoint_path must be set (see cfg.sam2_checkpoint)"
    assert os.path.exists(sam2_checkpoint_path), (
        f"SAM 2 checkpoint not found at {sam2_checkpoint_path}. "
        "Run checkpoints/download_sam2.sh or set cfg.sam2_checkpoint."
    )

    # Mixed precision/TF32 for speed (optional/safe guards)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    else:
        autocast = torch.autocast(device_type="cpu", dtype=torch.bfloat16)

    # --- Load models ---
    with autocast:
        # if True:
        from hydra.core.global_hydra import GlobalHydra

        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        # SAM2
        sam2_model = build_sam2(sam2_model_config, sam2_checkpoint_path, device=device)
        predictor = SAM2ImagePredictor(sam2_model)

        # GroundingDINO
        processor = AutoProcessor.from_pretrained(grounding_model_id)
        grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(grounding_model_id).to(device)

    T, _, H, W = video.shape
    all_masks_per_frame: List[np.ndarray] = []
    all_classes_per_frame: List[List[str]] = []

    # --- Per-frame processing ---
    for t in range(T):
        frame = video[t]  # (3,H,W)
        result = _process_frame_tensor(
            frame_tensor=frame,
            predictor=predictor,
            grounding_model=grounding_model,
            processor=processor,
            text_prompt=text_prompt,
            device=device,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        if result is None:
            all_masks_per_frame.append(np.zeros((0, H, W), dtype=bool))  # no classes
            all_classes_per_frame.append([])
            continue

        all_masks_per_frame.append(result["masks"])  # [Ci,H,W]
        all_classes_per_frame.append(result["class_names"])  # [Ci]

    # --- Align class indices across frames ---
    all_class_set = set()
    for cls_list in all_classes_per_frame:
        all_class_set.update(cls_list)
    class_list: List[str] = sorted(list(all_class_set))
    C = len(class_list)

    masks_tensor = np.zeros((T, C, H, W), dtype=bool)

    name_to_index = {name: i for i, name in enumerate(class_list)}
    for t, (masks_ci, names_ci) in enumerate(zip(all_masks_per_frame, all_classes_per_frame)):
        if len(names_ci) == 0:
            continue
        for cname, m in zip(names_ci, masks_ci):
            cidx = name_to_index[cname]
            masks_tensor[t, cidx] |= m  # merge across instances of the same class (already merged per-frame, but safe)

    masks_tensor_torch = torch.from_numpy(masks_tensor).float().to(device)  # f x n x h x w
    return ObjectMasks(masks=masks_tensor_torch, class_names=class_list)


def compute_segmentation(batch: Batch, cfg):
    """Compute object segmentation for videos"""
    segmentor = cfg.segmentor
    assert segmentor in ["v1", "v2"]
    if segmentor == "v1":
        text_prompt = "floor. person. countertop. table. basketball. football."
    elif segmentor == "v2":
        text_prompt = "floor . sky ."

    disk_cache = make_cache(f"{cfg.output_path}/object_segmentation")
    cache_key = ("object_segmentation", segmentor, text_prompt)

    return disk_cache(
        cache_key,
        lambda: segment_video(
            batch.videos,
            text_prompt=text_prompt,
            sam2_checkpoint_path=cfg.sam2_checkpoint,
            sam2_model_config=cfg.sam2_model_config,
        ),
    )
