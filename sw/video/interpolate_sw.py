#!/usr/bin/env python3
"""Software high-resolution FIACCEL video interpolation and RGB vs flow-upscale benchmark."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sw.verification.export_weights import NAMES, shapes
from sw.video.interpolate_video import (
    DEPTHS,
    DOWNSCALE_FILTERS,
    RANDOM_SHIFTS,
    UPSCALE_FILTERS,
    parse_size,
    probe,
)

SW_SCALE_MODES = ("none", "rgb", "flow")


def resolve_model_root(model_root=None):
    if model_root is not None:
        root = Path(model_root).resolve()
        if not (root / "model").is_dir():
            raise ValueError(f"Model directory not found under {root}")
        return root
    for candidate in (ROOT, ROOT / "FIACCEL"):
        if (candidate / "model").is_dir():
            return candidate
    raise ValueError("Cannot locate FIACCEL model directory; pass --model-root")


def resolve_infer_hw(width, height, infer_size=None, scale_factor=None, align_to=8):
    """Parse CLI WxH infer_size or scale_factor into PyTorch (H, W) tuple."""
    if infer_size is not None and scale_factor is not None:
        raise ValueError("Specify either --infer-size or --scale-factor, not both")
    if infer_size is not None:
        iw, ih = parse_size(infer_size, "--infer-size")
        return ih, iw
    if scale_factor is not None:
        sf = float(scale_factor)
        if not (0.0 < sf <= 1.0):
            raise ValueError(f"--scale-factor must be in (0, 1]; got {scale_factor}")
        if sf == 1.0:
            return height, width

        def scaled_dim(dim):
            target = dim * sf
            if dim >= align_to and align_to > 1:
                aligned = max(align_to, int(round(target / align_to)) * align_to)
                return min(dim, aligned)
            return max(1, min(dim, int(round(target))))

        return scaled_dim(height), scaled_dim(width)
    return height, width


def _require_torch():
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "PyTorch is required for SW model inference (install torch or activate the training environment)"
        ) from error
    return torch


def load_sw_pipeline(
    *,
    quantized_model=None,
    checkpoint=None,
    random_weights=False,
    seed=20261028,
    model_type="hardware_qat",
    model_root=None,
    device="cpu",
    selective_transfer=True,
    scale_mode="none",
    infer_hw=None,
    scale_factor=None,
    downscale_filter="bilinear",
    upscale_filter="bilinear",
    align_to=8,
):
    torch = _require_torch()
    root = resolve_model_root(model_root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from model.hardware_qat import HardwareFlow, HardwarePipeline
    from model.pipeline import FIACCELPipeline

    scale_kwargs = dict(
        scale_mode=scale_mode,
        infer_size=infer_hw,
        scale_factor=scale_factor,
        downscale_mode=downscale_filter,
        upscale_mode=upscale_filter,
        align_to=align_to,
    )

    if quantized_model is not None:
        qpath = Path(quantized_model).resolve()
        qdoc = json.loads(qpath.read_text())
        flow = HardwareFlow(
            initial_mapping=str(qpath),
            selective_transfer=selective_transfer,
            use_rmsnorm=None,
            use_bias=None,
        )
        pipeline = HardwarePipeline(
            flow,
            pixel_flow_scale=int(qdoc.get("pixel_flow_scale", 0)),
            **scale_kwargs,
        )
        source_info = {"type": "quantized_model", "path": str(qpath)}
    elif random_weights:
        rng = random.Random(seed)
        document = {
            "depths": DEPTHS,
            "output_channels": 3,
            "layers": {
                name: dict(
                    shape=list(shape),
                    shift=shift,
                    values=[rng.randint(-128, 127) for _ in range(math.prod(shape))],
                )
                for name, shape, shift in zip(NAMES, shapes(DEPTHS), RANDOM_SHIFTS)
            },
        }
        flow = HardwareFlow(selective_transfer=selective_transfer)
        flow.load_mapping(document)
        pipeline = HardwarePipeline(flow, **scale_kwargs)
        source_info = {"type": "random_int8", "seed": seed}
    elif checkpoint is not None:
        ckpt_path = Path(checkpoint).resolve()
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        prefix = "model.flow_estimation."
        if any(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if model_type == "hardware_qat":
            flow = HardwareFlow(selective_transfer=selective_transfer)
            flow.load_state_dict(state)
            pipeline = HardwarePipeline(flow, **scale_kwargs)
        else:
            from model.flow_estimation import flow_estimation, flow_estimation_int

            cls = flow_estimation if model_type == "float" else flow_estimation_int
            flow = cls(selective_transfer=selective_transfer)
            flow.load_state_dict(state)
            pipeline = FIACCELPipeline(flow, **scale_kwargs)
        source_info = {"type": f"checkpoint:{model_type}", "path": str(ckpt_path)}
    else:
        raise ValueError("Provide --quantized-model, --checkpoint, or --random-weights")

    return pipeline.to(device).eval(), source_info


def rgb24_bytes_to_tensor(raw, height, width, device):
    torch = _require_torch()
    arr = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(height, width, 3)
    return arr.permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0


def tensor_to_rgb24_bytes(tensor):
    torch = _require_torch()
    out = (tensor[0].permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8).contiguous().cpu()
    return ctypes.string_at(out.data_ptr(), out.numel())


def read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    data = b"".join(chunks)
    if not data:
        return None
    if len(data) != size:
        raise RuntimeError(f"Truncated RGB24 frame: expected {size} bytes, got {len(data)}")
    return data


def _terminate_process(proc):
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_sw_video(
    source,
    destination,
    *,
    pipeline,
    source_info,
    device,
    ffmpeg,
    ffprobe,
    scale_mode="none",
    infer_size=None,
    scale_factor=None,
    align_to=8,
    downscale_filter="bilinear",
    upscale_filter="bilinear",
    overwrite=False,
    audio=False,
    crf=18,
    threads=2,
    preset="fast",
):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Input and output paths must differ")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {destination}; use --overwrite")
    if destination.suffix.lower() not in (".mp4", ".mov", ".mkv"):
        raise ValueError("Choose an .mp4, .mov or .mkv output")

    stream, fps = probe(source, ffprobe)
    width, height = int(stream["width"]), int(stream["height"])
    if scale_mode == "none":
        ih, iw = height, width
    else:
        ih, iw = resolve_infer_hw(width, height, infer_size=infer_size, scale_factor=scale_factor, align_to=align_to)
    output_fps = fps * 2
    frame_bytes = width * height * 3

    destination.parent.mkdir(parents=True, exist_ok=True)
    evidence = destination.with_name(destination.name + ".fiaccel")
    evidence.mkdir(exist_ok=True)
    decode_log = evidence / "decode.log"
    encode_log = evidence / "encode.log"

    pipeline.reset_stream()
    input_frames = 0
    interpolated_frames = 0
    output_frames = 0
    t_begin = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=".fiaccel_sw_", dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        decoder_cmd = [
            str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", str(threads), "-i", str(source), "-map", "0:v:0", "-an",
            "-vf", f"fps={fps.numerator}/{fps.denominator}", "-pix_fmt", "rgb24",
            "-threads", str(threads), "-f", "rawvideo", "pipe:1",
        ]
        encoder_cmd = [
            str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", f"{output_fps.numerator}/{output_fps.denominator}", "-i", "pipe:0",
        ]
        if audio:
            encoder_cmd += ["-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac"]
        encoder_cmd += [
            "-c:v", "libx264", "-preset", str(preset), "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", str(threads), str(temporary),
        ]

        dec_proc = enc_proc = None
        with decode_log.open("wb") as dlog, encode_log.open("wb") as elog:
            try:
                dec_proc = subprocess.Popen(decoder_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=dlog)
                enc_proc = subprocess.Popen(encoder_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=elog)
                last_raw = None
                while True:
                    raw = read_exact(dec_proc.stdout, frame_bytes)
                    if raw is None:
                        break
                    input_frames += 1
                    frame = rgb24_bytes_to_tensor(raw, height, width, device)
                    midpoint = pipeline.forward_frame(
                        frame,
                        scale_mode=scale_mode,
                        infer_size=(ih, iw) if scale_mode != "none" else None,
                        downscale_mode=downscale_filter,
                        upscale_mode=upscale_filter,
                    )
                    if midpoint is not None:
                        enc_proc.stdin.write(tensor_to_rgb24_bytes(midpoint))
                        interpolated_frames += 1
                        output_frames += 1
                    enc_proc.stdin.write(raw)
                    output_frames += 1
                    last_raw = raw
                if last_raw is None:
                    raise RuntimeError("Input video contains no complete frames")
                enc_proc.stdin.write(last_raw)
                output_frames += 1
                enc_proc.stdin.close()
                dec_proc.stdout.close()
                dec_code = dec_proc.wait()
                enc_code = enc_proc.wait()
                if dec_code != 0:
                    raise RuntimeError(f"FFmpeg decode failed ({dec_code}); see {decode_log}")
                if enc_code != 0:
                    raise RuntimeError(f"FFmpeg encode failed ({enc_code}); see {encode_log}")
            finally:
                _terminate_process(dec_proc)
                _terminate_process(enc_proc)

        output_stream, actual_fps = probe(temporary, ffprobe, count=True, expected_size=(width, height))
        if actual_fps != output_fps or int(output_stream["nb_read_frames"]) != 2 * input_frames:
            raise RuntimeError("Encoded output FPS/frame count mismatch")
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Output appeared during encoding: {destination}")
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)

    elapsed = time.perf_counter() - t_begin
    fmr = getattr(pipeline.flow_estimation, "feature_reuse", None)
    report = dict(
        result="PASS",
        backend=f"PyTorch SW ({device})",
        model=source_info,
        input=str(source),
        output=str(destination),
        input_fps=str(fps),
        output_fps=str(output_fps),
        io_size=f"{width}x{height}",
        infer_size=f"{iw}x{ih}",
        scale_mode=scale_mode,
        downscale_filter=downscale_filter,
        upscale_filter=upscale_filter,
        input_frames=input_frames,
        interpolated_frames=interpolated_frames,
        output_frames=output_frames,
        stream_seconds=elapsed,
        interpolated_fps=(interpolated_frames / elapsed) if elapsed > 0 else 0.0,
        ms_per_pair=(elapsed * 1000.0 / interpolated_frames) if interpolated_frames > 0 else 0.0,
        fmr_writes=fmr.writes if fmr is not None else 0,
        fmr_skips=fmr.skips if fmr is not None else 0,
    )
    (evidence / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _load_image_tensor(path, device):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    width, height = image.size
    return rgb24_bytes_to_tensor(image.tobytes(), height, width, device), (width, height)


def _save_tensor_image(tensor, path):
    from PIL import Image

    h, w = tensor.shape[-2:]
    raw = tensor_to_rgb24_bytes(tensor)
    Image.frombytes("RGB", (w, h), raw).save(path)


def _extract_video_triplets(video_path, ffmpeg, ffprobe, device, max_triplets=5, stride=1):
    stream, fps = probe(video_path, ffprobe)
    width, height = int(stream["width"]), int(stream["height"])
    frame_bytes = width * height * 3
    needed_frames = 3 + (max_triplets - 1) * stride
    cmd = [
        str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path), "-map", "0:v:0", "-an",
        "-vf", f"fps={fps.numerator}/{fps.denominator}",
        "-frames:v", str(needed_frames), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = []
    try:
        while len(frames) < needed_frames:
            raw = read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break
            frames.append(rgb24_bytes_to_tensor(raw, height, width, device))
        stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"FFmpeg decode failed ({code}): {stderr_text.strip()}")
    finally:
        _terminate_process(proc)

    triplets = []
    for idx in range(0, len(frames) - 2, stride):
        triplets.append((frames[idx], frames[idx + 1], frames[idx + 2]))
        if len(triplets) >= max_triplets:
            break
    if not triplets:
        raise RuntimeError("Video contains fewer than 3 frames for triplet comparison")
    return triplets, (width, height)


def run_compare(
    *,
    pipeline,
    source_info,
    triplets,
    size_wh,
    modes,
    infer_size=None,
    scale_factor=None,
    align_to=8,
    downscale_filter="bilinear",
    upscale_filter="bilinear",
    save_dir=None,
):
    torch = _require_torch()
    width, height = size_wh
    ih, iw = resolve_infer_hw(width, height, infer_size=infer_size, scale_factor=scale_factor, align_to=align_to)
    if save_dir is not None:
        save_dir = Path(save_dir).resolve()
        save_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    with torch.no_grad():
        for mode in modes:
            if mode not in SW_SCALE_MODES:
                raise ValueError(f"Unsupported mode {mode!r}; expected subset of {SW_SCALE_MODES}")
            psnrs, l1s, max_errs, times_ms = [], [], [], []
            for idx, (prev_f, gt_f, curr_f) in enumerate(triplets):
                t0 = time.perf_counter()
                pred = pipeline.interpolate(
                    prev_f,
                    curr_f,
                    scale_mode=mode,
                    infer_size=(ih, iw) if mode != "none" else None,
                    downscale_mode=downscale_filter,
                    upscale_mode=upscale_filter,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                pred_u8 = (pred * 255.0).round().clamp(0, 255)
                gt_u8 = (gt_f * 255.0).round().clamp(0, 255)
                diff = (pred_u8 - gt_u8).abs()
                mse = diff.pow(2).mean().item()
                psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
                psnrs.append(psnr)
                l1s.append(diff.mean().item())
                max_errs.append(int(diff.max().item()))
                times_ms.append(elapsed_ms)
                if save_dir is not None:
                    _save_tensor_image(pred, save_dir / f"triplet{idx:03d}_{mode}.png")
                    if mode == modes[0]:
                        _save_tensor_image(gt_f, save_dir / f"triplet{idx:03d}_gt.png")
            results[mode] = dict(
                infer_size=f"{width}x{height}" if mode == "none" else f"{iw}x{ih}",
                triplets=len(triplets),
                mean_psnr_db=sum(psnrs) / len(psnrs),
                mean_l1_u8=sum(l1s) / len(l1s),
                max_abs_error_u8=max(max_errs),
                mean_ms=sum(times_ms) / len(times_ms),
            )
    return dict(
        result="PASS",
        model=source_info,
        io_size=f"{width}x{height}",
        downscale_filter=downscale_filter,
        upscale_filter=upscale_filter,
        modes=results,
    )


def _add_model_args(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--quantized-model", type=Path, help="Exported quantized_model.json (exact INT8)")
    source.add_argument("--checkpoint", type=Path, help="PyTorch checkpoint / state_dict")
    source.add_argument("--random-weights", action="store_true", help="Untrained random INT8 for smoke tests")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--model-type", choices=("hardware_qat", "float", "int"), default="hardware_qat")
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--disable-fmr", action="store_true")


def _add_scale_args(parser):
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--infer-size", default=None, help="Low-res inference size WxH (e.g. 1920x1080 or 960x544)")
    scale.add_argument("--scale-factor", type=float, default=None, help="Scale factor in (0, 1] (e.g. 0.5)")
    parser.add_argument("--align-to", type=int, default=8, help="Round scaled dims to multiple of N (default 8)")
    parser.add_argument("--downscale-filter", choices=DOWNSCALE_FILTERS, default="bilinear")
    parser.add_argument("--upscale-filter", choices=UPSCALE_FILTERS, default="bilinear")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    video = sub.add_parser("video", help="Interpolate a video in SW with native, RGB-scale, or flow-upscale mode")
    video.add_argument("input", type=Path)
    video.add_argument("output", type=Path)
    _add_model_args(video)
    _add_scale_args(video)
    video.add_argument("--scale-mode", choices=SW_SCALE_MODES, default="none")
    video.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    video.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    video.add_argument("--overwrite", action="store_true")
    video.add_argument("--audio", action="store_true")
    video.add_argument("--crf", type=int, choices=range(52), default=18)
    video.add_argument("--threads", type=int, default=2)
    video.add_argument("--preset", default="fast")

    cmp_p = sub.add_parser("compare", help="Compare native, RGB-scale, and flow-upscale PSNR/L1/latency")
    _add_model_args(cmp_p)
    _add_scale_args(cmp_p)
    cmp_p.add_argument("--modes", default="none,rgb,flow", help="Comma-separated modes from {none,rgb,flow}")
    cmp_p.add_argument("--prev", type=Path, help="Previous image path (triplet mode)")
    cmp_p.add_argument("--gt", type=Path, help="Ground-truth midpoint image path (triplet mode)")
    cmp_p.add_argument("--curr", type=Path, help="Next image path (triplet mode)")
    cmp_p.add_argument("--video", type=Path, help="Video path for consecutive-frame triplet evaluation")
    cmp_p.add_argument("--max-triplets", type=int, default=5)
    cmp_p.add_argument("--stride", type=int, default=1)
    cmp_p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    cmp_p.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    cmp_p.add_argument("--save-dir", type=Path, default=None)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "video" and args.scale_mode == "none" and (args.infer_size or args.scale_factor is not None):
            raise ValueError("Pass --scale-mode rgb or --scale-mode flow when specifying --infer-size or --scale-factor")
        torch = _require_torch()
        if args.torch_threads is not None:
            if args.torch_threads < 1:
                raise ValueError("--torch-threads must be positive")
            torch.set_num_threads(args.torch_threads)
        pipeline, source_info = load_sw_pipeline(
            quantized_model=args.quantized_model,
            checkpoint=args.checkpoint,
            random_weights=args.random_weights,
            seed=args.seed,
            model_type=args.model_type,
            model_root=args.model_root,
            device=args.device,
            selective_transfer=not args.disable_fmr,
            downscale_filter=args.downscale_filter,
            upscale_filter=args.upscale_filter,
            align_to=args.align_to,
        )
        if args.command == "video":
            report = run_sw_video(
                args.input,
                args.output,
                pipeline=pipeline,
                source_info=source_info,
                device=args.device,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
                scale_mode=args.scale_mode,
                infer_size=args.infer_size,
                scale_factor=args.scale_factor,
                align_to=args.align_to,
                downscale_filter=args.downscale_filter,
                upscale_filter=args.upscale_filter,
                overwrite=args.overwrite,
                audio=args.audio,
                crf=args.crf,
                threads=args.threads,
                preset=args.preset,
            )
        else:
            modes = [m.strip() for m in args.modes.split(",") if m.strip()]
            if not modes:
                raise ValueError("--modes must specify at least one mode")
            if args.video is not None:
                triplets, size_wh = _extract_video_triplets(
                    args.video, args.ffmpeg, args.ffprobe, args.device,
                    max_triplets=args.max_triplets, stride=args.stride,
                )
            elif args.prev and args.gt and args.curr:
                p_t, sz0 = _load_image_tensor(args.prev, args.device)
                g_t, sz1 = _load_image_tensor(args.gt, args.device)
                c_t, sz2 = _load_image_tensor(args.curr, args.device)
                if not (sz0 == sz1 == sz2):
                    raise ValueError(f"Triplet image sizes differ: {sz0}, {sz1}, {sz2}")
                triplets, size_wh = [(p_t, g_t, c_t)], sz0
            else:
                raise ValueError("Provide either --video or all of --prev, --gt, --curr")
            report = run_compare(
                pipeline=pipeline,
                source_info=source_info,
                triplets=triplets,
                size_wh=size_wh,
                modes=modes,
                infer_size=args.infer_size,
                scale_factor=args.scale_factor,
                align_to=args.align_to,
                downscale_filter=args.downscale_filter,
                upscale_filter=args.upscale_filter,
                save_dir=args.save_dir,
            )
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
