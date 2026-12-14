#!/usr/bin/env python3
"""Decode video, interpolate on U200 (native or high-res scaled), and encode at twice the FPS."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sw.verification.export_weights import NAMES, export, shapes

DEPTHS = [8, 16, 32, 64, 32, 16, 8]
RANDOM_SHIFTS = [8, 9, 10, 11, 11, 11, 11, 10, 10, 9, 8, 3]
MAX_KERNEL_WIDTH = 1920
MAX_KERNEL_HEIGHT = 1080
DEFAULT_WEIGHTS = ROOT / "weights/u200_int8_abc/config.hex"
SCALE_MODES = ("rgb", "flow")
DOWNSCALE_FILTERS = ("bilinear", "area", "bicubic")
UPSCALE_FILTERS = ("bilinear", "bicubic")
SUMMARY = re.compile(r"VIDEO_SUMMARY (.*)")
PROFILE = re.compile(r"HOST_PROFILE (.*)")


def parse_size(spec, flag="size"):
    parts = str(spec).lower().split("x")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid {flag} (expected WxH): {spec}")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0 or width > 16384 or height > 16384:
        raise ValueError(f"Out-of-range {flag}: {spec}")
    return width, height


def default_kernel_size(width, height, max_width=MAX_KERNEL_WIDTH, max_height=MAX_KERNEL_HEIGHT):
    """Choose the largest valid multiple-of-8 kernel size preserving aspect ratio within U200 limits."""
    if (8 <= width <= max_width and 8 <= height <= max_height
            and width % 8 == 0 and height % 8 == 0):
        return width, height
    ratio = min(max_width / width, max_height / height, 1.0)
    kw = max(8, min(max_width, int(round((width * ratio) / 8.0)) * 8))
    kh = max(8, min(max_height, int(round((height * ratio) / 8.0)) * 8))
    return kw, kh


def validate_kernel_size(width, height, max_width=MAX_KERNEL_WIDTH, max_height=MAX_KERNEL_HEIGHT):
    if (width < 8 or height < 8 or width > max_width or height > max_height
            or width % 8 != 0 or height % 8 != 0):
        raise ValueError(
            f"Invalid kernel size {width}x{height} "
            f"(must be multiples of 8 within {max_width}x{max_height})"
        )
    return width, height


def random_weights(destination, seed):
    """Generate complete signed INT8 coefficients in the production layout."""
    rng = random.Random(seed)
    document = {"depths": DEPTHS, "output_channels": 3, "layers": {}}
    for name, shape, shift in zip(NAMES, shapes(DEPTHS), RANDOM_SHIFTS):
        document["layers"][name] = dict(shape=shape, shift=shift,
            values=[rng.randint(-128, 127) for _ in range(math.prod(shape))])
    export(document, destination)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(training="untrained random INT8; I/O validation only", seed=seed)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return destination / "config.hex"


def probe(path, ffprobe, count=False, expected_size=None):
    command = [str(ffprobe), "-v", "error", "-select_streams", "v:0"]
    if count:
        command += ["-count_frames"]
    result = subprocess.run(command + ["-show_streams", "-of", "json", str(path)],
                            capture_output=True, text=True, check=True)
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError("Input contains no video stream")
    stream = streams[0]
    width, height = int(stream["width"]), int(stream["height"])
    if width <= 0 or height <= 0 or width > 16384 or height > 16384:
        raise ValueError(f"Unsupported video resolution: {width}x{height}")
    if expected_size is not None and (width, height) != expected_size:
        raise ValueError(
            f"Video resolution mismatch: expected {expected_size[0]}x{expected_size[1]}, got {width}x{height}"
        )
    try:
        fps = Fraction(stream.get("avg_frame_rate", "0/1"))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("Cannot determine the input frame rate") from error
    if fps <= 0:
        raise ValueError("Cannot determine the input frame rate")
    return stream, fps


def pipeline(commands, log_paths):
    """Connect bounded OS pipes; stderr goes to files to avoid deadlocks."""
    processes, logs = [], []
    try:
        for index, (command, log_path) in enumerate(zip(commands, log_paths)):
            log = log_path.open("wb")
            logs.append(log)
            source = processes[-1].stdout if processes else subprocess.DEVNULL
            process = subprocess.Popen(command, stdin=source,
                stdout=subprocess.PIPE if index + 1 < len(commands) else subprocess.DEVNULL,
                stderr=log)
            if processes:
                processes[-1].stdout.close()
            processes.append(process)
        while True:
            codes = [process.poll() for process in processes]
            failed = [i for i, code in enumerate(codes) if code not in (None, 0)]
            if failed:
                index = failed[0]
                raise RuntimeError(f"Video stage {index + 1} failed ({codes[index]}); see {log_paths[index]}")
            if all(code is not None for code in codes):
                break
            time.sleep(0.05)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdout is not None:
                process.stdout.close()
        for log in logs:
            log.close()


def run_video(source, destination, xclbin, host, weights, ffmpeg, ffprobe,
              *, overwrite=False, audio=False, strict=False, crf=18, threads=2,
              preset="fast", decode_threads=None, encode_threads=None,
              resize_threads=None, kernel_size=None, io_size=None, cycle_budget=None,
              min_interpolated_fps=None, scale_mode="flow",
              downscale_filter="bilinear", upscale_filter="bilinear",
              pixel_flow=True):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Input and output paths must differ")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {destination}; use --overwrite")
    if destination.suffix.lower() not in (".mp4", ".mov", ".mkv"):
        raise ValueError("Choose an .mp4, .mov or .mkv output")
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"Unsupported --scale-mode {scale_mode!r}; expected one of {SCALE_MODES}")
    if downscale_filter not in DOWNSCALE_FILTERS:
        raise ValueError(f"Unsupported --downscale-filter {downscale_filter!r}; expected one of {DOWNSCALE_FILTERS}")
    if upscale_filter not in UPSCALE_FILTERS:
        raise ValueError(f"Unsupported --upscale-filter {upscale_filter!r}; expected one of {UPSCALE_FILTERS}")
    if scale_mode == "flow" and (downscale_filter != "bilinear" or upscale_filter != "bilinear"):
        raise ValueError("U200 --scale-mode flow supports bilinear resampling only")
    stream, fps = probe(source, ffprobe)
    src_w, src_h = int(stream["width"]), int(stream["height"])
    if io_size:
        io_w, io_h = parse_size(io_size, "--io-size")
        if (io_w, io_h) != (src_w, src_h):
            raise ValueError(
                f"--io-size {io_w}x{io_h} must match decoded input resolution {src_w}x{src_h}"
            )
    else:
        io_w, io_h = src_w, src_h
    if kernel_size:
        kw, kh = validate_kernel_size(*parse_size(kernel_size, "--kernel-size"))
    else:
        kw, kh = default_kernel_size(io_w, io_h)
    output_fps = fps * 2
    dec_threads = threads if decode_threads is None else decode_threads
    enc_threads = threads if encode_threads is None else encode_threads
    destination.parent.mkdir(parents=True, exist_ok=True)
    evidence = destination.with_name(destination.name + ".fiaccel")
    evidence.mkdir(exist_ok=True)
    logs = [evidence / name for name in ("decode.log", "host.log", "encode.log")]
    with tempfile.TemporaryDirectory(prefix=".fiaccel_", dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        decoder = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
            "-threads", str(dec_threads), "-i", str(source), "-map", "0:v:0", "-an",
            "-vf", f"fps={fps.numerator}/{fps.denominator}", "-pix_fmt", "rgb24",
            "-threads", str(dec_threads), "-f", "rawvideo", "pipe:1"]
        accelerator = [str(Path(host).resolve()), str(Path(xclbin).resolve()),
                       "--video-stream", "--weights", str(Path(weights).resolve())]
        if strict:
            accelerator.append("--enforce-cycle-budget")
        if kernel_size or (kw, kh) != (1920, 1080):
            accelerator += ["--kernel-size", f"{kw}x{kh}"]
        if io_size or (io_w, io_h) != (1920, 1080):
            accelerator += ["--io-size", f"{io_w}x{io_h}"]
        if resize_threads is not None:
            accelerator += ["--resize-threads", str(resize_threads)]
        accelerator += ["--scale-mode", scale_mode]
        if downscale_filter != "bilinear":
            accelerator += ["--downscale-filter", downscale_filter]
        if upscale_filter != "bilinear":
            accelerator += ["--upscale-filter", upscale_filter]
        accelerator.append("--pixel-flow" if pixel_flow else "--no-pixel-flow")
        if cycle_budget is not None:
            accelerator += ["--cycle-budget", str(cycle_budget)]
        encoder = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{io_w}x{io_h}",
            "-framerate", f"{output_fps.numerator}/{output_fps.denominator}", "-i", "pipe:0"]
        if audio:
            encoder += ["-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac"]
        encoder += ["-c:v", "libx264", "-preset", str(preset), "-crf", str(crf),
                    "-pix_fmt", "yuv420p", "-threads", str(enc_threads), str(temporary)]
        pipeline([decoder, accelerator, encoder], logs)
        host_text = logs[1].read_text()
        matches = SUMMARY.findall(host_text)
        if len(matches) != 1:
            raise RuntimeError(f"Missing unique host completion summary: {logs[1]}")
        counts = {key: int(value) for key, value in
                  (word.split("=", 1) for word in matches[0].split())}
        profile = {}
        profile_matches = PROFILE.findall(host_text)
        if profile_matches:
            for word in profile_matches[-1].split():
                key, value = word.split("=", 1)
                try:
                    profile[key] = float(value) if "." in value or "e" in value.lower() else int(value)
                except ValueError:
                    profile[key] = value
        if min_interpolated_fps is not None:
            measured_fps = profile.get("interpolated_fps")
            if measured_fps is None or float(measured_fps) < min_interpolated_fps:
                raise RuntimeError(f"Measured interpolated_fps={measured_fps} below target {min_interpolated_fps}")
        n = counts["input_frames"]
        if (counts["width"], counts["height"]) != (io_w, io_h):
            raise RuntimeError(
                f"Host frame dimensions mismatch: expected {io_w}x{io_h}, got {counts['width']}x{counts['height']}"
            )
        if n < 1 or counts["output_frames"] != 2*n or counts["interpolated_frames"] != n-1:
            raise RuntimeError("Host frame accounting mismatch")
        output_stream, actual_fps = probe(temporary, ffprobe, count=True, expected_size=(io_w, io_h))
        if actual_fps != output_fps or int(output_stream["nb_read_frames"]) != 2*n:
            raise RuntimeError("Encoded output FPS/frame count mismatch")
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Output appeared during encoding: {destination}")
        # A completed output becomes visible only after all three stages pass.
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
    backend = "XRT hw_emu" if os.environ.get("XCL_EMULATION_MODE") == "hw_emu" else "U200 XRT"
    report = dict(result="PASS", backend=backend, input=str(source), output=str(destination),
        input_fps=str(fps), output_fps=str(output_fps),
        io_size=f"{io_w}x{io_h}", kernel_size=f"{kw}x{kh}",
        scale_mode=scale_mode, downscale_filter=downscale_filter, upscale_filter=upscale_filter,
        pixel_flow=pixel_flow,
        **counts,
        last_frame="repeated once to preserve duration", audio=audio,
        weights=str(Path(weights).resolve()), weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
        xclbin=str(Path(xclbin).resolve()), commands=[decoder, accelerator, encoder])
    if profile:
        report["host_profile"] = profile
        if "interpolated_fps" in profile:
            report["interpolated_fps"] = float(profile["interpolated_fps"])
        if "stream_seconds" in profile:
            report["stream_seconds"] = float(profile["stream_seconds"])
    manifest = Path(weights).parent / "manifest.json"
    if manifest.is_file():
        information = json.loads(manifest.read_text())
        report.update(weight_manifest=str(manifest.resolve()),
            weight_training=information.get("training", "user-provided coefficients"),
            random_seed=information.get("seed"))
    (evidence / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--xclbin", type=Path, required=True)
    parser.add_argument("--host", type=Path, default=ROOT/"build/fiaccel_u200_final/host")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weights", type=Path, default=None,
                         help=f"config.hex path (default: {DEFAULT_WEIGHTS.relative_to(ROOT)})")
    weights.add_argument("--random-weights", action="store_true", help="untrained; I/O validation only")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--audio", action="store_true", help="also encode the original audio")
    parser.add_argument("--enforce-cycle-budget", action="store_true")
    parser.add_argument("--crf", type=int, choices=range(52), default=18)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--preset", default="fast")
    parser.add_argument("--decode-threads", type=int, default=None)
    parser.add_argument("--encode-threads", type=int, default=None)
    parser.add_argument("--resize-threads", type=int, default=None)
    parser.add_argument("--kernel-size", default=None)
    parser.add_argument("--io-size", default=None)
    parser.add_argument("--scale-mode", choices=SCALE_MODES, default="flow")
    parser.add_argument("--downscale-filter", choices=DOWNSCALE_FILTERS, default="bilinear")
    parser.add_argument("--upscale-filter", choices=UPSCALE_FILTERS, default="bilinear")
    parser.add_argument("--pixel-flow", action=argparse.BooleanOptionalAction, default=True,
                        help="use fixed pixel-scale (255) flow mode for A+B+C weights (default: enabled)")
    parser.add_argument("--cycle-budget", type=int, default=None)
    parser.add_argument("--min-interpolated-fps", type=float, default=None)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        config = args.weights if args.weights is not None else DEFAULT_WEIGHTS
        if args.random_weights:
            config = random_weights(args.output.resolve().with_name(args.output.name + ".fiaccel")/"random_weights", args.seed)
        report = run_video(args.input, args.output, args.xclbin, args.host, config,
            args.ffmpeg, args.ffprobe, overwrite=args.overwrite, audio=args.audio,
            strict=args.enforce_cycle_budget, crf=args.crf, threads=args.threads,
            preset=args.preset, decode_threads=args.decode_threads,
            encode_threads=args.encode_threads, resize_threads=args.resize_threads,
            kernel_size=args.kernel_size, io_size=args.io_size, cycle_budget=args.cycle_budget,
            min_interpolated_fps=args.min_interpolated_fps,
            scale_mode=args.scale_mode, downscale_filter=args.downscale_filter,
            upscale_filter=args.upscale_filter, pixel_flow=args.pixel_flow)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
