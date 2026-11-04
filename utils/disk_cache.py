import hashlib
import json
from pathlib import Path
from typing import Any, Callable, TypeVar
from loguru import logger

import torch

T = TypeVar("T")


def make_cache(location: Path | str | None):
    if location is not None and isinstance(location, str):
        location = Path(location)

    def cache(key: Any, fallback: Callable[[], T]) -> T:
        # If there's no cache location, the cache is disabled.
        if location is None:
            return fallback()

        key_str = hashlib.sha256(json.dumps(key).encode("utf-8")).digest().hex()

        path = location / f"{key_str}.torch"
        if path.exists():
            # Attempt to load the cached item.
            key_loaded, value = torch.load(path, weights_only=False)

            # If there was a hash collision and the keys don't actually match, throw an
            # error so that the fallback can be used.
            if key != key_loaded:
                # Use the fallback to compute the value.
                value = fallback()
                # Cache the value.
                path.parent.mkdir(exist_ok=True, parents=True)
                torch.save((key, value), path)
                return value
            logger.info(f"Loaded cached {path}")

            return value
        else:
            # Use the fallback to compute the value.
            value = fallback()

            # Cache the value.
            path.parent.mkdir(exist_ok=True, parents=True)
            torch.save((key, value), path)

            return value

    return cache
