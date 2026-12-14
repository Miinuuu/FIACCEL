# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Sequence, Tuple, Union

import torchvision
from training.data.augmentations import (
    RandomChannelPermute,
    RandomGaussianNoise,
    RandomPhotometricJitter,
    RandomSeptupletStride,
    RandomStaticFrame,
    RandomTemporalReverse,
    RandomVerticalFlipVideo,
)
from training.data.video_data_api import VimeoDataset
from training.data.Vimeo90kSeptuplet import Vimeo90kSeptuplet
from training.data.Vimeo90kTriplet import Vimeo90kTriplet
from training.data.x4k import X4K1000FPSTriplet
from pytorch_lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, default_collate
from torchvision.transforms import (
    CenterCrop,
    Compose,
    RandomChoice,
    RandomCrop,
    RandomHorizontalFlip,
    RandomResizedCrop,
)

class VimeoDataModule(LightningDataModule):
    """
    PyTorch Lightning data module version of ``Vimeo90kSeptuplet``.

    Args:
        data_dir: root directory of Vimeo dataset.
        train_batch_size: the batch size to use during training.
        val_batch_size: the batch size to use during validation.
        patch_size: the size of the crop to take from the original images.
        num_workers: the number of parallel workers to create to load data
            items (see PyTorch's Dataloader documentation for more details).
        pin_memory: whether prepared items should be loaded into pinned memory
            or not. This improves performance on GPUs.
    """

    def __init__(
        self,
        data_dir: str,
        name:str = 'Vimeo90kTriplet',
        train_batch_size: int = 8,
        val_batch_size: int = 8,
        video_crop_size: Union[int, Sequence[int]] = (256, 256),
        num_workers: int = 2,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: Optional[int] = None,
        drop_last: bool = False,
        augment_generalize: bool = False,
        crop_scale: Tuple[float, float] = (0.6, 1.0),
        temporal_reverse_p: float = 0.5,
        vertical_flip_p: float = 0.5,
        channel_permute_p: float = 0.5,
        photometric_p: float = 0.8,
        brightness_jitter: float = 0.25,
        contrast_jitter: float = 0.25,
        gamma_jitter: float = 0.2,
        noise_p: float = 0.3,
        noise_std_range: Tuple[float, float] = (0.002, 0.015),
        static_frame_p: float = 0.05,
        septuplet_strides: Sequence[int] = (1, 2, 3),
        x4k_dir: Optional[str] = None,
        x4k_samples_per_epoch: int = 20000,
        x4k_strides: Sequence[int] = (4, 8, 12, 16, 24, 32),
        x4k_holdout_scenes: Sequence[str] = (),
        x4k_crop_scale: Tuple[float, float] = (0.20, 1.0),
    ):
        super().__init__()

        self.data_dir = data_dir
        self.name=name
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.video_crop_size = video_crop_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers and num_workers > 0
        self.prefetch_factor = int(prefetch_factor) if (prefetch_factor is not None and num_workers > 0) else None
        self.drop_last = bool(drop_last)
        self.augment_generalize = bool(augment_generalize)
        self.crop_scale = tuple(float(v) for v in crop_scale)
        self.temporal_reverse_p = float(temporal_reverse_p)
        self.vertical_flip_p = float(vertical_flip_p)
        self.channel_permute_p = float(channel_permute_p)
        self.photometric_p = float(photometric_p)
        self.brightness_jitter = float(brightness_jitter)
        self.contrast_jitter = float(contrast_jitter)
        self.gamma_jitter = float(gamma_jitter)
        self.noise_p = float(noise_p)
        self.noise_std_range = tuple(float(v) for v in noise_std_range)
        self.static_frame_p = float(static_frame_p)
        self.septuplet_strides = tuple(int(s) for s in septuplet_strides)
        self.x4k_dir = str(x4k_dir) if x4k_dir else None
        self.x4k_samples_per_epoch = int(x4k_samples_per_epoch)
        self.x4k_strides = tuple(int(s) for s in x4k_strides)
        self.x4k_holdout_scenes = tuple(str(s) for s in x4k_holdout_scenes)
        self.x4k_crop_scale = tuple(float(v) for v in x4k_crop_scale)

    def _video_transform(
        self, mode: str, crop_scale: Optional[Tuple[float, float]] = None, is_septuplet: Optional[bool] = None
    ) -> torchvision.transforms.Compose:
        scaling = []
        use_septuplet = (self.name == 'Vimeo90kSeptuplet') if is_septuplet is None else is_septuplet
        eff_crop_scale = self.crop_scale if crop_scale is None else crop_scale
        if use_septuplet:
            scaling.append(
                RandomSeptupletStride(
                    strides=self.septuplet_strides,
                    deterministic_center=(mode != "train"),
                )
            )
        if mode == "train":
            augmentations = [
                RandomChoice(
                    [
                        RandomCrop(
                            size=self.video_crop_size,
                            pad_if_needed=True,
                            padding_mode="edge",
                        ),
                        RandomResizedCrop(
                            size=self.video_crop_size,
                            scale=eff_crop_scale,
                            antialias=True,
                        ),
                    ]
                ),
                RandomHorizontalFlip(p=0.5),
            ]
            if self.augment_generalize:
                augmentations.extend(
                    [
                        RandomVerticalFlipVideo(p=self.vertical_flip_p),
                        RandomTemporalReverse(p=self.temporal_reverse_p),
                        RandomChannelPermute(p=self.channel_permute_p),
                        RandomPhotometricJitter(
                            brightness=self.brightness_jitter,
                            contrast=self.contrast_jitter,
                            gamma=self.gamma_jitter,
                            p=self.photometric_p,
                        ),
                        RandomGaussianNoise(
                            std_range=self.noise_std_range,
                            p=self.noise_p,
                            inputs_only=True,
                        ),
                        RandomStaticFrame(p=self.static_frame_p),
                    ]
                )
        else:
            augmentations = [CenterCrop(size=self.video_crop_size)]

        return Compose(scaling + augmentations)

    def _custom_collate(self, batch) -> VimeoDataset:
        batch = default_collate(batch)
        return VimeoDataset(video_tensor=batch)

    def setup(self, stage: Optional[str] = None) -> None:
        if self.name == 'Vimeo90kTriplet':

            self.train_dataset = Vimeo90kTriplet(
                root=self.data_dir,
                as_video=True,
                tensor_transform=self._video_transform(mode="train"),
                split="train",
            )

            self.val_dataset = Vimeo90kTriplet(
                root=self.data_dir,
                as_video=True,
                tensor_transform=self._video_transform(mode="test"),
                split="test",
            )
            self.test_dataset = Vimeo90kTriplet(
                root=self.data_dir,
                as_video=True,
                tensor_transform=self._video_transform(mode="test"),
                split="test",
            )

        elif self.name == 'Vimeo90kSeptuplet' :
            self.train_dataset = Vimeo90kSeptuplet(
                root=self.data_dir,
                as_video=True,
                tensor_transform=self._video_transform(mode="train"),
                split="train",
            )

            self.val_dataset = Vimeo90kSeptuplet(
                root=self.data_dir,
                as_video=True,
                tensor_transform=self._video_transform(mode="test"),
                split="test",
            )
            self.test_dataset = Vimeo90kSeptuplet(
                root=self.data_dir,
                as_video=True,
                tensor_transform=self._video_transform(mode="test"),
                split="test",
            )

        if self.x4k_dir is not None and self.x4k_samples_per_epoch > 0:
            x4k_train = X4K1000FPSTriplet(
                root=self.x4k_dir,
                split="train",
                strides=self.x4k_strides,
                samples_per_epoch=self.x4k_samples_per_epoch,
                exclude_scenes=self.x4k_holdout_scenes,
                tensor_transform=self._video_transform(
                    mode="train",
                    crop_scale=self.x4k_crop_scale,
                    is_septuplet=False,
                ),
            )
            self.train_dataset = ConcatDataset([self.train_dataset, x4k_train])

    def _loader_kwargs(self) -> dict:
        kwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "collate_fn": self._custom_collate,
            "persistent_workers": self.persistent_workers,
        }
        if self.prefetch_factor is not None:
            kwargs["prefetch_factor"] = self.prefetch_factor
        return kwargs

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            drop_last=self.drop_last,
            **self._loader_kwargs(),
        )

    def val_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            **self._loader_kwargs(),
        )
    
    def test_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            **self._loader_kwargs(),
        )
