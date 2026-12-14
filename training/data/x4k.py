"""Scene-disjoint multi-stride X4K1000FPS triplet dataset for OOD generalization training."""
from pathlib import Path
import random
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset

try:
    from torchvision.io import ImageReadMode, read_image
except Exception:  # pragma: no cover - fallback when torchvision.io lacks libpng
    read_image = None
    ImageReadMode = None


def _load_png_tensor(path: Path) -> Tensor:
    if read_image is not None and ImageReadMode is not None:
        try:
            return read_image(str(path), mode=ImageReadMode.RGB).float().div_(255.0)
        except Exception:
            pass
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


class X4K1000FPSTriplet(Dataset):
    """Samples multi-stride triplets (t0, t0+s, t0+2s) from complete 65-frame X4K clips.

    Clips are filtered at scene granularity so evaluation scenes in ``exclude_scenes``
    are strictly excluded from training without leakage.
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        strides: Sequence[int] = (4, 8, 12, 16, 24, 32),
        samples_per_epoch: int = 20000,
        exclude_scenes: Sequence[str] = (),
        include_scenes: Sequence[str] = (),
        min_frames: int = 65,
        tensor_transform: Optional[Callable[[Tensor], Tensor]] = None,
    ) -> None:
        self.root = Path(root)
        split_dir = self.root / split if (self.root / split).is_dir() else self.root
        if not split_dir.is_dir():
            raise FileNotFoundError(f"X4K1000FPS directory not found: {split_dir}")

        self.strides = tuple(int(s) for s in strides)
        if not self.strides or any(s < 1 for s in self.strides):
            raise ValueError(f"strides must contain positive integers; got {strides}")
        max_needed = 2 * max(self.strides) + 1
        self.min_frames = max(int(min_frames), max_needed)
        self.samples_per_epoch = int(samples_per_epoch)
        self.tensor_transform = tensor_transform

        exclude_set = {str(s) for s in exclude_scenes}
        include_set = {str(s) for s in include_scenes}

        clips = []
        last_name = f"{self.min_frames - 1:04d}.png"
        for scene_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            scene_name = scene_dir.name
            if exclude_set and scene_name in exclude_set:
                continue
            if include_set and scene_name not in include_set:
                continue
            for clip_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir()):
                # Check first & last frame exist and are non-empty so concurrent extraction is safe.
                f0 = clip_dir / "0000.png"
                fl = clip_dir / last_name
                if f0.is_file() and fl.is_file() and f0.stat().st_size > 1000 and fl.stat().st_size > 1000:
                    clips.append(clip_dir)

        if not clips:
            raise RuntimeError(
                f"No complete >= {self.min_frames}-frame clips found under {split_dir} "
                f"(exclude={len(exclude_set)}, include={len(include_set)})"
            )
        self.clips = clips
        if self.samples_per_epoch <= 0:
            self.samples_per_epoch = len(self.clips)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> Tensor:
        clip = self.clips[idx % len(self.clips)]
        # On repeated passes within an epoch, pick a random clip when samples_per_epoch > len(clips)
        # while still visiting every clip uniformly at least once.
        if idx >= len(self.clips):
            clip = self.clips[random.randrange(len(self.clips))]
        stride = random.choice(self.strides)
        max_start = self.min_frames - 1 - 2 * stride
        t0 = random.randint(0, max_start)
        frames = [
            _load_png_tensor(clip / f"{t0:04d}.png"),
            _load_png_tensor(clip / f"{t0 + stride:04d}.png"),
            _load_png_tensor(clip / f"{t0 + 2 * stride:04d}.png"),
        ]
        video = torch.stack(frames, dim=0)
        if self.tensor_transform is not None:
            video = self.tensor_transform(video)
        return video
