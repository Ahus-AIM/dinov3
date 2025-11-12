# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
import random

import numpy as np


class MaskingGenerator:
    def __init__(
        self,
        input_size,
        num_masking_patches=None,
        min_num_patches=4,
        max_num_patches=None,
        min_aspect=0.3,
        max_aspect=None,
    ):
        if isinstance(input_size, int):
            input_size = (1, input_size, input_size)
        elif isinstance(input_size, tuple):
            if len(input_size) == 2:
                input_size = (1, *input_size)
            elif len(input_size) != 3:
                raise ValueError(f"Expected 2D or 3D input_size, got {input_size}")
        else:
            raise TypeError(f"Unsupported input_size type: {type(input_size)}")

        self.timeslices, self.height, self.width = input_size

        self.num_patches = self.timeslices * self.height * self.width
        self.num_masking_patches = num_masking_patches

        self.min_num_patches = min_num_patches
        self.max_num_patches = (
            num_masking_patches if max_num_patches is None else max_num_patches
        )

        max_aspect = max_aspect or 1 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __repr__(self):
        repr_str = "Generator(T=%d, H=%d, W=%d -> [%d ~ %d], max = %d, %.3f ~ %.3f)" % (
            self.timeslices,
            self.height,
            self.width,
            self.min_num_patches,
            self.max_num_patches,
            self.num_masking_patches,
            self.log_aspect_ratio[0],
            self.log_aspect_ratio[1],
        )
        return repr_str

    def get_shape(self):
        return self.timeslices, self.height, self.width

    def _mask(self, mask, max_mask_patches):
        delta = 0
        for _ in range(10):
            target_volume = random.uniform(self.min_num_patches, max_mask_patches)
            depth = 1 if self.timeslices == 1 else random.randint(1, min(self.timeslices, int(round(target_volume))))
            depth = max(depth, 1)
            target_area = max(target_volume / depth, 1.0)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            h = min(max(h, 1), self.height)
            w = min(max(w, 1), self.width)
            if depth > self.timeslices:
                depth = self.timeslices

            if h <= self.height and w <= self.width:
                top = random.randint(0, self.height - h) if h < self.height else 0
                left = random.randint(0, self.width - w) if w < self.width else 0
                front = random.randint(0, self.timeslices - depth) if depth < self.timeslices else 0

                block = mask[front : front + depth, top : top + h, left : left + w]
                num_masked = block.sum()
                block_size = block.size
                newly_masked = block_size - num_masked
                # Overlap
                if 0 < newly_masked <= max_mask_patches:
                    block[:] = True
                    delta += newly_masked

            if delta > 0:
                break
        return delta

    def __call__(self, num_masking_patches=0):
        mask = np.zeros(shape=self.get_shape(), dtype=bool)
        mask_count = 0
        while mask_count < num_masking_patches:
            max_mask_patches = num_masking_patches - mask_count
            if self.max_num_patches is not None:
                max_mask_patches = min(max_mask_patches, self.max_num_patches)

            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break
            else:
                mask_count += delta

        return self.complete_mask_randomly(mask, num_masking_patches)

    def complete_mask_randomly(self, mask, num_masking_patches):
        shape = mask.shape
        m2 = mask.flatten()
        remaining = int(num_masking_patches - m2.sum())
        if remaining <= 0:
            return m2.reshape(shape)

        available = np.where(~m2)[0]
        if remaining > len(available):
            remaining = len(available)
        if remaining > 0:
            to_add = np.random.choice(available, size=remaining, replace=False)
            m2[to_add] = True
        return m2.reshape(shape)
