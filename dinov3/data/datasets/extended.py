# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from typing import Any, Optional, Tuple

from torchvision.datasets import VisionDataset

from .decoders import Decoder, ImageDataDecoder, TargetDecoder


class ExtendedVisionDataset(VisionDataset):
    def __init__(
        self,
        image_decoder: Decoder = ImageDataDecoder,
        target_decoder: Decoder = TargetDecoder,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore
        self.image_decoder = image_decoder
        self.target_decoder = target_decoder

    def get_image_data(self, index: int) -> bytes:
        raise NotImplementedError

    def get_target(self, index: int) -> Any:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        try:
            image_data = self.get_image_data(index)
            image = self.image_decoder(image_data).decode()
        except Exception as e:
            raise RuntimeError(f"can not read image for sample {index}") from e
        target = self.get_target(index)
        target = self.target_decoder(target).decode()

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target

    def __len__(self) -> int:
        raise NotImplementedError


class ExtendedVolumeDataset(VisionDataset):
    """Dataset base for volumetric (e.g., T×H×W) data."""

    def __init__(
        self,
        *args,
        volume_decoder: Optional[type[Decoder]] = None,
        target_decoder: type[Decoder] = TargetDecoder,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.volume_decoder = volume_decoder
        self.target_decoder = target_decoder

    def get_volume_entry(self, index: int) -> Tuple[Any, Any, Optional[dict]]:
        """Return (volume, target, metadata) for `index`."""
        raise NotImplementedError

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        try:
            volume, target, metadata = self.get_volume_entry(index)
        except Exception as e:
            raise RuntimeError(f"can not read volume sample {index}") from e

        if self.volume_decoder is not None:
            volume = self.volume_decoder(volume).decode()
        if self.target_decoder is not None:
            target = self.target_decoder(target).decode()

        if self.transforms is not None:
            transformed = self.transforms.transform(volume, metadata)
            if isinstance(transformed, tuple):
                volume, target = transformed
            else:
                volume = transformed
        else:
            volume = self.transform(volume, metadata)
            if self.target_transform is not None:
                target = self.target_transform(target)

        if (
            isinstance(volume, dict)
            and metadata
            and ("metadata" not in volume or not volume["metadata"])
        ):
            volume["metadata"] = metadata

        return volume, target

    def __len__(self) -> int:
        raise NotImplementedError
