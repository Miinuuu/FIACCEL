#!/usr/bin/env python3
"""Compare baseline vs generalized INT8 FIACCEL models on Vimeo-90K and X4K1000FPS OOD."""
import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / "FIACCEL"):
    if (candidate / "model").is_dir():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        break

from model.hardware_qat import HardwareFlow, HardwarePipeline  # noqa: E402
from torchmetrics.functional.image import (  # noqa: E402
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)


def _load_rgb_tensor(path: str) -> torch.Tensor:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def _center_crop(tensor: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    _, h, w = tensor.shape
    top = max(0, (h - crop_h) // 2)
    left = max(0, (w - crop_w) // 2)
    return tensor[:, top : top + crop_h, left : left + crop_w]


class VimeoTripletEvalDataset(Dataset):
    def __init__(self, root: str, split_file: str = "tri_testlist.txt", max_samples: int = 0, center_crop=None):
        self.root = Path(root)
        list_path = self.root / split_file
        with open(list_path, "r", encoding="utf-8") as fh:
            seqs = [line.strip() for line in fh if line.strip()]
        if max_samples > 0:
            seqs = seqs[:max_samples]
        self.seqs = seqs
        self.center_crop = center_crop

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        seq_dir = self.root / "sequences" / self.seqs[idx]
        i0 = _load_rgb_tensor(str(seq_dir / "im1.png"))
        gt = _load_rgb_tensor(str(seq_dir / "im2.png"))
        i1 = _load_rgb_tensor(str(seq_dir / "im3.png"))
        if self.center_crop is not None:
            ch, cw = self.center_crop
            i0 = _center_crop(i0, ch, cw)
            gt = _center_crop(gt, ch, cw)
            i1 = _center_crop(i1, ch, cw)
        return i0, gt, i1


def discover_x4k_clips(x4k_root: str, clips_per_scene: int = 3, include_scenes=None):
    """Deterministically select complete 65-frame clips across selected scenes."""
    root = Path(x4k_root)
    split_dir = root / "train" if (root / "train").is_dir() else root
    scenes = sorted(p for p in split_dir.iterdir() if p.is_dir())
    if include_scenes:
        inc = {str(s) for s in include_scenes}
        scenes = [p for p in scenes if p.name in inc]
    selected = []
    required = ("0000.png", "0008.png", "0016.png", "0032.png", "0064.png")
    for scene in scenes:
        clips = sorted(p for p in scene.iterdir() if p.is_dir())
        picked = 0
        for clip in clips:
            if not all((clip / name).is_file() and (clip / name).stat().st_size > 1000 for name in required):
                continue
            # Ensure the whole clip finished extracting (all 65 frames present).
            if len(glob.glob(str(clip / "*.png"))) < 65:
                continue
            try:
                for name in required:
                    with Image.open(clip / name) as im:
                        im.verify()
            except Exception:
                continue
            selected.append(clip)
            picked += 1
            if picked >= clips_per_scene:
                break
    return selected


class X4KTripletEvalDataset(Dataset):
    def __init__(self, clips, frame_indices=(0, 16, 32)):
        self.clips = list(clips)
        self.names = tuple(f"{idx:04d}.png" for idx in frame_indices)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int):
        clip = self.clips[idx]
        i0 = _load_rgb_tensor(str(clip / self.names[0]))
        gt = _load_rgb_tensor(str(clip / self.names[1]))
        i1 = _load_rgb_tensor(str(clip / self.names[2]))
        return i0, gt, i1


def apply_perturbation(i0, gt, i1, mode: str, batch_idx: int):
    if mode == "clean":
        return i0, gt, i1
    if mode == "dark":
        gamma = 1.35
        scale = 0.55
        f = lambda x: (x.clamp(0.0, 1.0).pow(gamma) * scale).clamp(0.0, 1.0)
        return f(i0), f(gt), f(i1)
    if mode == "bright_contrast":
        f = lambda x: ((x - 0.5) * 1.30 + 0.5 + 0.12).clamp(0.0, 1.0)
        return f(i0), f(gt), f(i1)
    if mode == "noisy":
        gen = torch.Generator(device="cpu").manual_seed(20261214 + batch_idx)
        n0 = torch.randn(i0.shape, generator=gen, dtype=i0.dtype).to(i0.device) * 0.015
        n1 = torch.randn(i1.shape, generator=gen, dtype=i1.dtype).to(i1.device) * 0.015
        # Evaluate denoising/robustness against clean ground truth.
        return (i0 + n0).clamp(0.0, 1.0), gt, (i1 + n1).clamp(0.0, 1.0)
    if mode == "dark_noisy":
        gamma = 1.35
        scale = 0.55
        f = lambda x: (x.clamp(0.0, 1.0).pow(gamma) * scale).clamp(0.0, 1.0)
        d0, dgt, d1 = f(i0), f(gt), f(i1)
        gen = torch.Generator(device="cpu").manual_seed(30261214 + batch_idx)
        n0 = torch.randn(d0.shape, generator=gen, dtype=d0.dtype).to(d0.device) * 0.012
        n1 = torch.randn(d1.shape, generator=gen, dtype=d1.dtype).to(d1.device) * 0.012
        return (d0 + n0).clamp(0.0, 1.0), dgt, (d1 + n1).clamp(0.0, 1.0)
    if mode == "channel_bgr":
        return i0[:, [2, 1, 0]], gt[:, [2, 1, 0]], i1[:, [2, 1, 0]]
    if mode == "static":
        return i0, i0, i0
    raise ValueError(f"Unknown perturbation mode: {mode}")


@torch.no_grad()
def evaluate_loader(
    pipeline: HardwarePipeline,
    loader: DataLoader,
    device: torch.device,
    *,
    perturbation: str = "clean",
    scale_mode: str = "none",
    infer_size=None,
    downscale_mode: str = "bilinear",
    upscale_mode: str = "bilinear",
    measure_symmetry: bool = False,
):
    psnr_uint8_sum = 0.0
    psnr_float_sum = 0.0
    l1_255_sum = 0.0
    ssim_sum = 0.0
    sym_l1_255_sum = 0.0
    sym_psnr_sum = 0.0
    total = 0

    for batch_idx, (i0, gt, i1) in enumerate(loader):
        i0 = i0.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        i1 = i1.to(device, non_blocking=True)
        i0, gt, i1 = apply_perturbation(i0, gt, i1, perturbation, batch_idx)

        pred = pipeline.interpolate(
            i0,
            i1,
            scale_mode=scale_mode,
            infer_size=infer_size,
            downscale_mode=downscale_mode,
            upscale_mode=upscale_mode,
        )

        pred_u8 = (pred * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
        gt_u8 = (gt * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
        bsz = gt.shape[0]

        psnr_u8 = peak_signal_noise_ratio(pred_u8, gt_u8, data_range=255, dim=(1, 2, 3), reduction="none")
        psnr_f = peak_signal_noise_ratio(pred, gt, data_range=1.0, dim=(1, 2, 3), reduction="none")
        # Clamp inf (e.g. exact-zero MSE on static frames) to 100 dB for stable averaging
        psnr_u8 = torch.where(torch.isfinite(psnr_u8), psnr_u8, torch.full_like(psnr_u8, 100.0))
        psnr_f = torch.where(torch.isfinite(psnr_f), psnr_f, torch.full_like(psnr_f, 100.0))

        l1_255 = (pred_u8.float() - gt_u8.float()).abs().mean(dim=(1, 2, 3))
        ssim = structural_similarity_index_measure(pred, gt, data_range=1.0, reduction="none")

        psnr_uint8_sum += float(psnr_u8.sum().item())
        psnr_float_sum += float(psnr_f.sum().item())
        l1_255_sum += float(l1_255.sum().item())
        ssim_sum += float(ssim.sum().item())

        if measure_symmetry:
            pred_rev = pipeline.interpolate(
                i1,
                i0,
                scale_mode=scale_mode,
                infer_size=infer_size,
                downscale_mode=downscale_mode,
                upscale_mode=upscale_mode,
            )
            rev_u8 = (pred_rev * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
            sym_l1 = (pred_u8.float() - rev_u8.float()).abs().mean(dim=(1, 2, 3))
            sym_psnr = peak_signal_noise_ratio(pred_u8, rev_u8, data_range=255, dim=(1, 2, 3), reduction="none")
            sym_psnr = torch.where(torch.isfinite(sym_psnr), sym_psnr, torch.full_like(sym_psnr, 100.0))
            sym_l1_255_sum += float(sym_l1.sum().item())
            sym_psnr_sum += float(sym_psnr.sum().item())

        total += bsz

    result = {
        "samples": total,
        "psnr_uint8": psnr_uint8_sum / max(total, 1),
        "psnr_float": psnr_float_sum / max(total, 1),
        "l1_255": l1_255_sum / max(total, 1),
        "ssim": ssim_sum / max(total, 1),
    }
    if measure_symmetry:
        result["sym_l1_255"] = sym_l1_255_sum / max(total, 1)
        result["sym_psnr_uint8"] = sym_psnr_sum / max(total, 1)
    return result


def load_pipeline(quantized_model_path: str, device: torch.device, pixel_flow_scale_override=None) -> HardwarePipeline:
    doc = json.loads(Path(quantized_model_path).read_text())
    use_rmsnorm = bool(doc.get("norm_layers"))
    use_bias = any("bias" in v for v in doc.get("layers", {}).values())
    flow = HardwareFlow(
        initial_mapping=quantized_model_path,
        selective_transfer=True,
        use_rmsnorm=use_rmsnorm,
        use_bias=use_bias,
    )
    pixel_flow_scale = (
        int(pixel_flow_scale_override)
        if pixel_flow_scale_override is not None
        else int(doc.get("pixel_flow_scale", 0))
    )
    pipe = HardwarePipeline(flow, pixel_flow_scale=pixel_flow_scale)
    pipe.eval()
    pipe.to(device)
    return pipe


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Named quantized_model.json in label=path format (can be passed multiple times)",
    )
    parser.add_argument("--vimeo-dir", required=True, help="Path to vimeo_triplet directory")
    parser.add_argument("--x4k-dir", default="", help="Optional path to X4K1000FPS directory")
    parser.add_argument("--vimeo-stress-samples", type=int, default=500)
    parser.add_argument("--x4k-clips-per-scene", type=int, default=3)
    parser.add_argument("--x4k-include-scenes", default="", help="Comma-separated scene names to include (for strict held-out eval)")
    parser.add_argument("--vimeo-batch-size", type=int, default=32)
    parser.add_argument("--x4k-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="", help="Optional path to write JSON report")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    models = []
    for item in args.model:
        if "=" not in item:
            raise ValueError(f"--model must be label=path[@scale=N], got {item!r}")
        label, rest = item.split("=", 1)
        scale_override = None
        if "@scale=" in rest:
            path, scale_str = rest.split("@scale=", 1)
            scale_override = int(scale_str)
        else:
            path = rest
        models.append((label.strip(), str(Path(path).resolve()), scale_override))

    t0 = time.time()
    print(f"Device: {device}, models: {[m[0] for m in models]}")

    # Build reusable DataLoaders once so every model sees identical samples.
    vimeo_256_loader = DataLoader(
        VimeoTripletEvalDataset(args.vimeo_dir, center_crop=(256, 256)),
        batch_size=args.vimeo_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    vimeo_full_loader = DataLoader(
        VimeoTripletEvalDataset(args.vimeo_dir, center_crop=None),
        batch_size=args.vimeo_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    vimeo_stress_loader = DataLoader(
        VimeoTripletEvalDataset(args.vimeo_dir, max_samples=args.vimeo_stress_samples, center_crop=None),
        batch_size=args.vimeo_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    x4k_clips = []
    x4k_loaders = {}
    if args.x4k_dir and Path(args.x4k_dir).is_dir():
        inc_scenes = [s.strip() for s in args.x4k_include_scenes.split(",") if s.strip()] if args.x4k_include_scenes else None
        x4k_clips = discover_x4k_clips(args.x4k_dir, clips_per_scene=args.x4k_clips_per_scene, include_scenes=inc_scenes)
        print(f"Discovered {len(x4k_clips)} verified 65-frame X4K1000FPS clips (include_scenes={inc_scenes})")
        for stride_label, indices in (("s8", (0, 8, 16)), ("s16", (0, 16, 32)), ("s32", (0, 32, 64))):
            x4k_loaders[stride_label] = DataLoader(
                X4KTripletEvalDataset(x4k_clips, frame_indices=indices),
                batch_size=args.x4k_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )

    suites = [
        ("vimeo_test_256", vimeo_256_loader, dict(perturbation="clean", scale_mode="none")),
        ("vimeo_test_full", vimeo_full_loader, dict(perturbation="clean", scale_mode="none")),
        ("vimeo_full_flow_256_500", vimeo_stress_loader, dict(perturbation="clean", scale_mode="flow", infer_size=(256, 256))),
        ("vimeo_symmetry_500", vimeo_stress_loader, dict(perturbation="clean", scale_mode="none", measure_symmetry=True)),
        ("vimeo_dark_500", vimeo_stress_loader, dict(perturbation="dark", scale_mode="none")),
        ("vimeo_bright_contrast_500", vimeo_stress_loader, dict(perturbation="bright_contrast", scale_mode="none")),
        ("vimeo_noisy_500", vimeo_stress_loader, dict(perturbation="noisy", scale_mode="none")),
        ("vimeo_channel_bgr_500", vimeo_stress_loader, dict(perturbation="channel_bgr", scale_mode="none")),
        ("vimeo_static_500", vimeo_stress_loader, dict(perturbation="static", scale_mode="none")),
    ]

    if x4k_clips:
        for stride_label in ("s8", "s16", "s32"):
            loader = x4k_loaders[stride_label]
            suites.append((f"x4k_{stride_label}_none", loader, dict(perturbation="clean", scale_mode="none")))
            suites.append(
                (
                    f"x4k_{stride_label}_rgb_384",
                    loader,
                    dict(perturbation="clean", scale_mode="rgb", infer_size=(384, 384)),
                )
            )
            suites.append(
                (
                    f"x4k_{stride_label}_flow_384",
                    loader,
                    dict(perturbation="clean", scale_mode="flow", infer_size=(384, 384)),
                )
            )
            suites.append(
                (
                    f"x4k_{stride_label}_flow_256",
                    loader,
                    dict(perturbation="clean", scale_mode="flow", infer_size=(256, 256)),
                )
            )
        suites.append(("x4k_s16_dark_noisy_none", x4k_loaders["s16"], dict(perturbation="dark_noisy", scale_mode="none")))
        suites.append(
            (
                "x4k_s16_dark_noisy_flow_256",
                x4k_loaders["s16"],
                dict(perturbation="dark_noisy", scale_mode="flow", infer_size=(256, 256)),
            )
        )

    report = {
        "device": str(device),
        "models": {label: {"path": path, "scale_override": sc} for label, path, sc in models},
        "x4k_clip_count": len(x4k_clips),
        "results": {label: {} for label, _, _ in models},
    }

    for label, path, sc in models:
        mt0 = time.time()
        print(f"\n=== Evaluating model: {label} ({path}, scale_override={sc}) ===", flush=True)
        pipe = load_pipeline(path, device, pixel_flow_scale_override=sc)
        for suite_name, loader, kwargs in suites:
            st0 = time.time()
            res = evaluate_loader(pipe, loader, device, **kwargs)
            res["elapsed_s"] = round(time.time() - st0, 2)
            report["results"][label][suite_name] = res
            extra = ""
            if "sym_l1_255" in res:
                extra = f" sym_L1={res['sym_l1_255']:.3f} sym_PSNR={res['sym_psnr_uint8']:.3f}"
            print(
                f"  {suite_name:30s} n={res['samples']:4d} "
                f"PSNR={res['psnr_uint8']:6.3f} dB  SSIM={res['ssim']:.4f}  "
                f"L1={res['l1_255']:5.3f}{extra}  ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
        print(f"Finished {label} in {time.time() - mt0:.1f}s", flush=True)

    # Print side-by-side delta summary when 2+ models are given (compare against first model).
    if len(models) >= 2:
        base_label = models[0][0]
        print(f"\n=== Delta Summary vs {base_label} ===")
        for comp_label, _, _ in models[1:]:
            print(f"\n-- {comp_label} minus {base_label} --")
            print(f"{'Benchmark':30s} | {'Base PSNR':>9s} | {'New PSNR':>9s} | {'dPSNR':>8s} | {'dSSIM':>8s} | {'dL1':>8s}")
            print("-" * 86)
            for suite_name, _, _ in suites:
                b = report["results"][base_label][suite_name]
                n = report["results"][comp_label][suite_name]
                dpsnr = n["psnr_uint8"] - b["psnr_uint8"]
                dssim = n["ssim"] - b["ssim"]
                dl1 = n["l1_255"] - b["l1_255"]
                print(
                    f"{suite_name:30s} | {b['psnr_uint8']:9.3f} | {n['psnr_uint8']:9.3f} | "
                    f"{dpsnr:+8.3f} | {dssim:+8.4f} | {dl1:+8.3f}"
                )
                if "sym_l1_255" in b:
                    print(
                        f"  -> symmetry_consistency      | L1={b['sym_l1_255']:.3f} (PSNR={b['sym_psnr_uint8']:.2f}) "
                        f"-> L1={n['sym_l1_255']:.3f} (PSNR={n['sym_psnr_uint8']:.2f}) "
                        f"[dL1={n['sym_l1_255']-b['sym_l1_255']:+.3f}, dPSNR={n['sym_psnr_uint8']-b['sym_psnr_uint8']:+.2f}]"
                    )

    report["total_elapsed_s"] = round(time.time() - t0, 2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()
