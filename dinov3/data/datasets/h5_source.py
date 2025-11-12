# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch

from .decoders import Decoder, TargetDecoder
from .extended import ExtendedVolumeDataset

try:  # pragma: no cover - optional workspace dependency
    from src.dataset.h5_dataset import H5Dataset
except Exception:  # pragma: no cover
    H5Dataset = None  # type: ignore

_DEFAULT_DIM_NAMES = ["frames", "beams_az", "beams_el", "samples"]


class H5Source(ExtendedVolumeDataset):
    """Expose volumetric H5Dataset samples to the DINOv3 pipeline."""

    def __init__(
        self,
        *,
        root: Optional[str] = None,
        h5_filenames: Optional[Sequence[str]] = None,
        dim_names: Optional[Sequence[str]] = None,
        modes: Optional[Dict[str, Any]] = None,
        crop_sizes: Optional[Dict[str, int]] = None,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        volume_decoder: Optional[type[Decoder]] = None,
        target_decoder: type[Decoder] = TargetDecoder,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
            volume_decoder=volume_decoder,
            target_decoder=target_decoder,
        )

        if H5Dataset is None:
            raise RuntimeError(
                "H5Dataset is not available. Ensure the project root (containing `src`) is on PYTHONPATH."
            )

        if root is None and h5_filenames is None:
            raise ValueError(
                "Either 'root' or 'h5_filenames' must be provided for H5Source."
            )

        dim_names_list = list(dim_names) if dim_names is not None else None
        dataset_kwargs: Dict[str, Any] = {
            "modes": modes,
            "crop_sizes": crop_sizes,
        }

        if root is not None:
            self._dataset = H5Dataset.create_dataset(
                folder_path=root,
                dim_names=dim_names_list,
                **{k: v for k, v in dataset_kwargs.items() if v is not None},
            )
        else:
            resolved_dim_names = dim_names_list or list(_DEFAULT_DIM_NAMES)
            files = [str(path) for path in h5_filenames or []]
            if not files:
                raise ValueError("Argument 'h5_filenames' was provided but empty.")
            self._dataset = H5Dataset(
                h5_filenames=files,
                dim_names=resolved_dim_names,
                **{k: v for k, v in dataset_kwargs.items() if v is not None},
            )

    def get_volume_entry(
        self, index: int
    ) -> tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
        volume, params, _ = self._dataset[index]
        tensor = self._prepare_volume(volume)
        metadata = self._extract_metadata(params)
        return tensor, params, metadata

    def __len__(self) -> int:
        return len(self._dataset)

    @staticmethod
    def _prepare_volume(data: Any) -> torch.Tensor:
        array = np.asarray(data)
        array = np.squeeze(array)
        if array.ndim < 3:
            raise ValueError(
                f"Expected at least 3 dims for volume, got shape {array.shape}"
            )
        while array.ndim > 3:
            t, h = array.shape[0], array.shape[1]
            array = array.reshape(t, h, -1)
        tensor = torch.as_tensor(array, dtype=torch.float32)
        if tensor.numel() > 0 and tensor.max().item() > 1.0:
            tensor = tensor / 255.0
        return tensor

    @staticmethod
    def _extract_metadata(params: Dict[str, Any] | None) -> Dict[str, Any]:
        if not isinstance(params, dict):
            return {}
        metadata: Dict[str, Any] = {}
        data_rate = params.get("DataRate")
        width = params.get("Width")
        depth_start = params.get("DepthStart")
        depth_end = params.get("DepthEnd")
        tilt = params.get("Tilt")

        if data_rate not in (None, 0):
            metadata["delta_time"] = 1.0 / data_rate
        if width is not None:
            metadata["angle_rad"] = width
        if depth_start is not None:
            metadata["min_depth"] = depth_start
        if depth_end is not None:
            metadata["max_depth"] = depth_end
        # if tilt is not None:
        #    metadata["tilt_rad"] = tilt

        return metadata
