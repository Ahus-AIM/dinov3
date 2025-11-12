# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger("dinov3")


def _to_tuple(value: int | Sequence[int], *, length: int) -> Tuple[int, ...]:
    if isinstance(value, Sequence):
        data = list(value)
        if len(data) != length:
            raise ValueError(f"Expected sequence of length {length}, got {data!r}")
        return tuple(int(v) for v in data)
    return tuple(int(value) for _ in range(length))


def _to_range(value: Sequence[float] | float) -> Tuple[float, float]:
    if isinstance(value, Sequence):
        if len(value) != 2:
            raise ValueError(f"Expected a pair for range specification, got {value!r}")
        return float(value[0]), float(value[1])
    scalar = float(value)
    return scalar, scalar


def _make_stats_tensor(values: Sequence[float] | float, length: int) -> torch.Tensor:
    if isinstance(values, Sequence):
        tensor = torch.tensor([float(v) for v in values], dtype=torch.float32)
    else:
        tensor = torch.tensor([float(values)], dtype=torch.float32)
    if tensor.numel() == 1:
        tensor = tensor.expand(length)
    elif tensor.numel() != length:
        raise ValueError(f"Expected stats with {length} entries, got {tensor.tolist()}")
    return tensor.view(length, 1, 1)


def _clamp_prob(prob: float) -> float:
    return float(min(max(prob, 0.0), 1.0))


def _resolve_resize_flags(
    flag: bool | Sequence[bool],
) -> Tuple[bool, bool, bool]:
    if isinstance(flag, Sequence) and not isinstance(flag, (str, bytes)):
        values = [bool(v) for v in flag]
        if len(values) == 0 or len(values) > 3:
            raise ValueError(
                "resize_temporal_dim expects 1-3 boolean entries when provided as a sequence"
            )
        if len(values) == 1:
            values = values * 3
        elif len(values) == 2:
            values = [values[0], values[1], values[1]]
        else:  # len(values) == 3
            values = values[:3]
        return bool(values[0]), bool(values[1]), bool(values[2])
    scalar = bool(flag)
    return scalar, scalar, scalar


@dataclass
class _CropConfig:
    target_size: Tuple[int, int, int]
    spatial_scale: Tuple[float, float]
    temporal_scale: Tuple[float, float]
    horizontal_flip_prob: float
    resize_time: bool = True


class _VolumeTransform:
    def __init__(
        self,
        cfg: _CropConfig,
        *,
        intensity_jitter: Tuple[float, float] = (1.0, 1.0),
        intensity_offset: Tuple[float, float] = (0.0, 0.0),
        blur_kernel_size: int | None = None,
        blur_sigma: float = 1.0,
        shared_jitter: bool = False,
    ) -> None:
        self.cfg = cfg
        self.intensity_jitter = intensity_jitter
        self.intensity_offset = intensity_offset
        self.blur_kernel_size = blur_kernel_size
        self.blur_sigma = blur_sigma
        self.shared_jitter = shared_jitter
        self._cached_jitter: Tuple[float, float] | None = None

    def _sample_temporal_slice(self, length: int) -> Tuple[int, int]:
        min_scale, max_scale = self.cfg.temporal_scale
        min_len = max(1, int(round(length * min_scale)))
        max_len = max(1, int(round(length * max_scale)))
        max_len = min(max_len, length)
        if min_len > max_len:
            min_len = max_len
        slice_len = max_len if min_len == max_len else random.randint(min_len, max_len)
        start = 0 if length == slice_len else random.randint(0, length - slice_len)
        return start, slice_len

    def _sample_spatial_slice(
        self, height: int, width: int
    ) -> Tuple[int, int, int, int]:
        min_scale, max_scale = self.cfg.spatial_scale
        area = height * width
        log_ratio_min, log_ratio_max = math.log(3.0 / 4.0), math.log(4.0 / 3.0)
        for _ in range(10):
            target_area = random.uniform(min_scale, max_scale) * area
            aspect_ratio = math.exp(random.uniform(log_ratio_min, log_ratio_max))
            crop_h = int(round(math.sqrt(target_area * aspect_ratio)))
            crop_w = int(round(math.sqrt(target_area / aspect_ratio)))
            if crop_h <= height and crop_w <= width:
                top = 0 if height == crop_h else random.randint(0, height - crop_h)
                left = 0 if width == crop_w else random.randint(0, width - crop_w)
                return top, left, crop_h, crop_w
        min_side = min(height, width)
        top = (height - min_side) // 2
        left = (width - min_side) // 2
        return top, left, min_side, min_side

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            value = value.flatten()[0].item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _transform_metadata(
        self,
        metadata: Dict[str, Any],
        *,
        slice_len: int,
        target_len: int,
        input_h: int,
        top: int,
        crop_h: int,
        input_w: int,
        crop_w: int,
    ) -> Dict[str, Any]:
        base = dict(metadata)
        delta_time = self._safe_float(base.get("delta_time"))
        if delta_time is not None and self.cfg.resize_time:
            if target_len > 0:
                base["delta_time"] = delta_time * float(slice_len) / float(target_len)

        min_depth = self._safe_float(base.get("min_depth"))
        max_depth = self._safe_float(base.get("max_depth"))
        if (
            min_depth is not None
            and max_depth is not None
            and max_depth > min_depth
            and input_h > 0
            and crop_h > 0
        ):
            depth_per_pixel = (max_depth - min_depth) / float(input_h)
            base["min_depth"] = min_depth + depth_per_pixel * float(top)
            base["max_depth"] = min_depth + depth_per_pixel * float(top + crop_h)

        angle = self._safe_float(base.get("angle_rad"))
        if angle is not None and input_w > 0:
            base["angle_rad"] = angle * float(crop_w) / float(input_w)
        return base

    def _match_temporal_target(
        self, volume: torch.Tensor, target_t: int
    ) -> torch.Tensor:
        current_t = volume.shape[-3]
        if current_t == target_t:
            return volume
        if current_t > target_t:
            max_offset = current_t - target_t
            start = 0 if max_offset == 0 else random.randint(0, max_offset)
            end = start + target_t
            indexer = [slice(None)] * volume.ndim
            indexer[-3] = slice(start, end)
            return volume[tuple(indexer)]
        repeats = [1] * volume.ndim
        repeats[-3] = math.ceil(target_t / current_t)
        expanded = volume.repeat(*repeats)
        indexer = [slice(None)] * expanded.ndim
        indexer[-3] = slice(0, target_t)
        return expanded[tuple(indexer)]

    def _resize(self, volume: torch.Tensor) -> torch.Tensor:
        target_t, target_h, target_w = self.cfg.target_size
        if self.cfg.resize_time:
            vol = volume.unsqueeze(0).unsqueeze(0)
            vol = F.interpolate(
                vol,
                size=(target_t, target_h, target_w),
                mode="trilinear",
                align_corners=False,
            )
            return vol.squeeze(0).squeeze(0)
        # Match the desired temporal length without interpolation, then resize spatial dims per-frame.
        matched = self._match_temporal_target(volume, target_t)
        frames = matched.unsqueeze(1)
        frames = F.interpolate(
            frames,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )
        return frames.squeeze(1)

    def _apply_intensity_jitter(self, volume: torch.Tensor) -> torch.Tensor:
        if self.intensity_jitter == (1.0, 1.0) and self.intensity_offset == (0.0, 0.0):
            return volume
        if self.shared_jitter and self._cached_jitter is not None:
            scale, offset = self._cached_jitter
        else:
            scale = random.uniform(*self.intensity_jitter)
            offset = random.uniform(*self.intensity_offset)
            if self.shared_jitter:
                self._cached_jitter = (scale, offset)
        return volume * scale + offset

    def _apply_blur(self, volume: torch.Tensor) -> torch.Tensor:
        if not self.blur_kernel_size or self.blur_kernel_size <= 1:
            return volume
        kernel_size = self.blur_kernel_size
        sigma = self.blur_sigma
        coords = (
            torch.arange(kernel_size, dtype=torch.float32, device=volume.device)
            - (kernel_size - 1) / 2
        )
        kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_3d = (
            kernel_1d[:, None, None]
            * kernel_1d[None, :, None]
            * kernel_1d[None, None, :]
        )
        kernel_3d = kernel_3d.unsqueeze(0).unsqueeze(0)
        padding = kernel_size // 2
        padded = F.pad(
            volume.unsqueeze(0).unsqueeze(0),
            (padding, padding, padding, padding, padding, padding),
            mode="replicate",
        )
        blurred = F.conv3d(padded, kernel_3d)
        return blurred.squeeze(0).squeeze(0)

    def __call__(
        self,
        volume: torch.Tensor,
        *,
        metadata: Dict[str, Any] | None = None,
        keep_pre_aug: bool = False,
    ):
        t_len, height, width = volume.shape[-3:]
        start_t, len_t = self._sample_temporal_slice(t_len)
        top, left, crop_h, crop_w = self._sample_spatial_slice(height, width)
        cropped = volume[
            ..., start_t : start_t + len_t, top : top + crop_h, left : left + crop_w
        ]
        resized = self._resize(cropped)
        flipped = False
        if random.random() < self.cfg.horizontal_flip_prob:
            resized = torch.flip(resized, dims=(-1,))
            flipped = True
        jittered = self._apply_intensity_jitter(resized)
        transformed = self._apply_blur(jittered)
        metadata_out = None
        if metadata is not None:
            metadata_out = self._transform_metadata(
                metadata,
                slice_len=len_t,
                target_len=self.cfg.target_size[0],
                input_h=height,
                top=top,
                crop_h=crop_h,
                input_w=width,
                crop_w=crop_w,
            )
        if keep_pre_aug:
            result = (transformed, resized)
        else:
            result = transformed
        if metadata is not None:
            return result, metadata_out
        return result

    def reset_shared_state(self) -> None:
        self._cached_jitter = None


class DataAugmentationDINO3D:
    """DINO-style augmentations for volumetric (T×H×W) tensors."""

    expects_metadata = True

    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        *,
        global_crops_size,
        local_crops_size,
        temporal_global_crops_scale=(1.0, 1.0),
        temporal_local_crops_scale=(1.0, 1.0),
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
        teacher_no_color_jitter=False,
        local_crops_subset_of_global_crops=False,
        horizontal_flips=True,
        mean=0.0,
        std=1.0,
        intensity_jitter=(0.9, 1.1),
        intensity_offset=(-0.05, 0.05),
        blur_kernel_size: int | None = 3,
        blur_sigma: float = 1.0,
        share_intensity_jitter: bool = False,
        resize_temporal_dim: bool | Sequence[bool] = True,
    ) -> None:
        self.local_crops_number = int(local_crops_number)
        self.expects_metadata = True
        self.teacher_no_color_jitter = teacher_no_color_jitter
        flip_prob = 0.5 if horizontal_flips else 0.0

        global_resize_time, local_resize_time, gram_resize_time = _resolve_resize_flags(
            resize_temporal_dim
        )

        global_cfg = _CropConfig(
            target_size=_to_tuple(global_crops_size, length=3),
            spatial_scale=_to_range(global_crops_scale),
            temporal_scale=_to_range(temporal_global_crops_scale),
            horizontal_flip_prob=_clamp_prob(flip_prob),
            resize_time=global_resize_time,
        )
        local_cfg = _CropConfig(
            target_size=_to_tuple(local_crops_size, length=3),
            spatial_scale=_to_range(local_crops_scale),
            temporal_scale=_to_range(temporal_local_crops_scale),
            horizontal_flip_prob=_clamp_prob(flip_prob),
            resize_time=local_resize_time,
        )

        jitter = _to_range(intensity_jitter)
        offset = _to_range(intensity_offset)
        blur = blur_kernel_size if blur_kernel_size and blur_kernel_size > 1 else None

        self.global_transform1 = _VolumeTransform(
            global_cfg,
            intensity_jitter=jitter,
            intensity_offset=offset,
            blur_kernel_size=blur,
            blur_sigma=blur_sigma,
            shared_jitter=share_intensity_jitter,
        )
        self.global_transform2 = _VolumeTransform(
            global_cfg,
            intensity_jitter=jitter,
            intensity_offset=offset,
            blur_kernel_size=blur,
            blur_sigma=blur_sigma,
            shared_jitter=share_intensity_jitter,
        )
        self.local_transform = _VolumeTransform(
            local_cfg,
            intensity_jitter=jitter,
            intensity_offset=offset,
            blur_kernel_size=blur,
            blur_sigma=blur_sigma,
        )

        if gram_teacher_crops_size is not None:
            gram_cfg = _CropConfig(
                target_size=_to_tuple(gram_teacher_crops_size, length=3),
                spatial_scale=_to_range(global_crops_scale),
                temporal_scale=_to_range(temporal_global_crops_scale),
                horizontal_flip_prob=_clamp_prob(flip_prob),
                resize_time=gram_resize_time,
            )
            self.gram_transform = _VolumeTransform(
                gram_cfg,
                intensity_jitter=(1.0, 1.0) if gram_teacher_no_distortions else jitter,
                intensity_offset=(0.0, 0.0) if gram_teacher_no_distortions else offset,
                blur_kernel_size=None if gram_teacher_no_distortions else blur,
                blur_sigma=blur_sigma,
            )
        else:
            self.gram_transform = None

        self.local_crops_subset = local_crops_subset_of_global_crops
        self.mean = mean
        self.std = std

    def _normalize(self, volume: torch.Tensor) -> torch.Tensor:
        t = volume.shape[0]
        mean = _make_stats_tensor(self.mean, t)
        std = _make_stats_tensor(self.std, t)
        return (volume - mean) / std.clamp(min=1e-6)

    def _prepare_metadata(
        self,
        metadata: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        return dict(metadata or {})

    def _shared_color_reset(self) -> None:
        self.global_transform1.reset_shared_state()
        self.global_transform2.reset_shared_state()
        if self.gram_transform is not None:
            self.gram_transform.reset_shared_state()

    def __call__(self, image: torch.Tensor, metadata: dict | None = None):
        if not isinstance(image, torch.Tensor):
            image = torch.as_tensor(image)
        if image.ndim != 3:
            raise ValueError(
                f"Expected a (T, H, W) tensor, got shape {tuple(image.shape)}"
            )
        volume = image.to(torch.float32)
        self._shared_color_reset()

        if metadata is not None:
            glob1_out, metadata_copy = self.global_transform1(
                volume,
                metadata=metadata,
                keep_pre_aug=self.teacher_no_color_jitter,
            )
            glob2_out, _ = self.global_transform2(
                volume,
                metadata=metadata,
                keep_pre_aug=self.teacher_no_color_jitter,
            )
        else:
            glob1_out = self.global_transform1(
                volume, keep_pre_aug=self.teacher_no_color_jitter
            )
            glob2_out = self.global_transform2(
                volume, keep_pre_aug=self.teacher_no_color_jitter
            )
            metadata_copy = self._prepare_metadata(metadata)
        if self.teacher_no_color_jitter:
            aug1, base1 = glob1_out
            aug2, base2 = glob2_out
        else:
            aug1 = glob1_out
            aug2 = glob2_out
            base1 = aug1
            base2 = aug2
        metadata_copy = self._prepare_metadata(metadata_copy)

        global_crop_1 = self._normalize(aug1)
        global_crop_2 = self._normalize(aug2)

        output = {
            "weak_flag": True,
            "global_crops": [global_crop_1, global_crop_2],
            "metadata": metadata_copy,
        }

        if self.teacher_no_color_jitter:
            teacher_1 = self._normalize(base1.clone())
            teacher_2 = self._normalize(base2.clone())
            output["global_crops_teacher"] = [teacher_1, teacher_2]
        else:
            output["global_crops_teacher"] = [
                global_crop_1.clone(),
                global_crop_2.clone(),
            ]

        if self.gram_transform is not None:
            gram1 = self._normalize(self.gram_transform(volume))
            gram2 = self._normalize(self.gram_transform(volume))
            output["gram_teacher_crops"] = [gram1, gram2]

        if self.local_crops_subset:
            base_source = aug1.detach()
            local_crops = []
            for _ in range(self.local_crops_number):
                local_aug = self.local_transform(base_source)
                local_crops.append(self._normalize(local_aug))
        else:
            local_crops = [
                self._normalize(self.local_transform(volume))
                for _ in range(self.local_crops_number)
            ]

        output["local_crops"] = local_crops
        output["offsets"] = ()
        return output
