# import contextlib
# import inspect
# import logging
# import sys
# import time
# import typing
import math
from functools import partial
from typing import (
    Sequence,
    Union,
)

import numpy as np
import torch
import torch as th
from torch.utils.data import default_collate


def pad_tensor(
    tensor: th.Tensor, shape: Sequence[int], value: Union[int, float] = 0, align: str = "front"
) -> th.Tensor:
    """Pads the input tensor with constant value to the specified shape in
    all dimensions.

    Args:
        tensor: Input tensor to be padded.

        shape: Targeted shape after padding.

        value: A constant value used to fill in the padded area.

        align: Describes how the original tensor will be placed in the padded
        tensor. Possible choices are "front", "back" and "center".
    """
    assert len(tensor.shape) == len(shape), "Targeted shape should have the same dimension as tensor."
    assert all(
        x >= y for x, y in zip(shape, tensor.shape)
    ), f"Targeted shape is smaller than the original tensor. ({shape} and {tensor.shape})"

    dtype, device = tensor.dtype, tensor.device
    for dim, size in enumerate(shape):
        pad_shape = [x if d != dim else size - x for d, x in enumerate(tensor.shape)]
        if pad_shape[dim] == 0:
            continue
        if align == "front":
            padding = th.empty(*pad_shape, dtype=dtype, device=device).fill_(value)
            tensor = th.cat([tensor, padding], dim=dim)
        elif align == "back":
            padding = th.empty(*pad_shape, dtype=dtype, device=device).fill_(value)
            tensor = th.cat([padding, tensor], dim=dim)
        elif align == "center":
            pad_shape1 = [x if d != dim else x // 2 for d, x in enumerate(pad_shape)]
            pad_shape2 = [x if d != dim else x - x // 2 for d, x in enumerate(pad_shape)]
            padding1 = th.empty(*pad_shape1, dtype=dtype, device=device).fill_(value)
            padding2 = th.empty(*pad_shape2, dtype=dtype, device=device).fill_(value)
            tensor = th.cat([padding1, tensor, padding2], dim=dim)
        else:
            raise ValueError(f"Unknown align type: {align}")
    return tensor


def pad_and_cat(
    tensors: Sequence[th.Tensor],
    dim: int = 0,
    value: Union[int, float] = 0,
    align: str = "front",
    pad_to_even: bool = False,
) -> th.Tensor:
    # Pad constants to all the mismatched dimensions and concatenate the tensors.
    # pad_to_even: pad output dimensions to be even numbers for video streaming
    assert len(tensors) > 0, "Must provide at least one tensor."
    if dim == -1:
        dim += len(tensors[0].shape)
    max_shape = []
    for i, x in enumerate(zip(*[t.shape for t in tensors])):
        x = max(x)
        # Round to even except for the RGB dimension and Batch dimension (assume first)
        if pad_to_even and x != 3 and i != 0:
            x = round_up_to_even(x)
        max_shape.append(x)
    padded_tensors = [
        pad_tensor(t, [*max_shape[:dim], t.shape[dim], *max_shape[(dim + 1) :]], value, align) for t in tensors
    ]
    return th.cat(padded_tensors, dim=dim)


def round_up_to_even(f: int) -> int:
    return math.ceil(f / 2.0) * 2


def dcn(a):
    """Convert a torch tensor to numpy array."""
    if isinstance(a, np.ndarray):
        return a
    return a.detach().cpu().numpy()


def recursive_apply(x, func):
    """Apply func to all elements of x. Works recursively on nested lists and dicts."""
    if isinstance(x, dict):
        return {k: recursive_apply(v, func) for k, v in x.items()}
    elif isinstance(x, list):
        return [recursive_apply(i, func) for i in x]
    elif isinstance(x, tuple):
        return tuple([recursive_apply(i, func) for i in x])
    elif callable(x):
        return x
    else:
        return func(x)


def _to_tensor_func(x):
    if isinstance(x, str):
        return x
    elif isinstance(x, torch.Tensor):
        return x.float()
    elif isinstance(x, (int, float, bool)):
        return x
    elif isinstance(x, np.ndarray):
        if x.dtype.type != np.str_:
            x = torch.from_numpy(x)
            if x.dtype == torch.double:
                x = x.float()
            return x
        else:
            return x
    else:
        return x
        return torch.tensor(x).float()


def _to_numpy_func(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return x


def _to_device_func(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return x


def to_tensor(x):
    """Convert all elements of x to torch tensors. Works recursively on nested lists and dicts."""
    return recursive_apply(x, _to_tensor_func)


def to_numpy(x):
    """Convert all elements from pytorch tensors to numpy arrays. Works recursively on nested lists and dicts."""
    return recursive_apply(x, _to_numpy_func)


def to_device(x, device):
    """Move all elements of x to the specified device. Works recursively on nested lists and dicts."""
    return recursive_apply(x, partial(_to_device_func, device=device))


def print_dict(d, prefix=""):
    for k, v in d.items():
        kk = prefix + (k if isinstance(k, str) else str(k))
        if isinstance(v, dict):
            print_dict(v, kk + "/")
        elif isinstance(v, int) or isinstance(v, float) or isinstance(v, str):
            print(kk, v)
        elif isinstance(v, list):
            print(kk, len(v))
        elif isinstance(v, (torch.Tensor, np.ndarray)):
            print(kk, v.dtype, v.shape)
        else:
            print(kk, type(v))


def careful_collate_fn(batch):

    # Avoid stacking certain keys
    avoid_keys = []
    nonstack = {}
    avail_keys = list(batch[0].keys())
    for key in avail_keys:
        if key in avoid_keys:
            nonstack[key] = [to_tensor(item.pop(key)) for item in batch]

    batch = default_collate(batch)
    batch.update(nonstack)
    return batch


def convert_to_buffer(module, persistent: bool = True):
    # Recurse over child modules.
    for name, child in list(module.named_children()):
        convert_to_buffer(child, persistent)

    # Also re-save buffers to change persistence.
    for name, parameter_or_buffer in (
        *module.named_parameters(recurse=False),
        *module.named_buffers(recurse=False),
    ):
        value = parameter_or_buffer.detach().clone()
        delattr(module, name)
        module.register_buffer(name, value, persistent=persistent)
