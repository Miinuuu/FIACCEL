"""Verify RTL-unchanged generalization augmentations, multi-loss, symmetry, EMA, and FMR-aware training."""
import random
import unittest

import torch

from model.flow_estimation import flow_estimation
from model.hardware_qat import HardwareFlow, HardwarePipeline
from model.loss import LapLoss, Ternary
from model.pipeline import FIACCELPipeline
from training.data.augmentations import (
    RandomChannelPermute,
    RandomGaussianNoise,
    RandomPhotometricJitter,
    RandomSeptupletStride,
    RandomStaticFrame,
    RandomTemporalReverse,
    RandomVerticalFlipVideo,
)


class GeneralizationTests(unittest.TestCase):
    def test_video_consistent_augmentations_preserve_shapes_and_invariants(self):
        torch.manual_seed(11)
        random.seed(11)
        triplet = torch.rand(3, 3, 32, 48)

        rev = RandomTemporalReverse(p=1.0)(triplet)
        torch.testing.assert_close(rev[0], triplet[2])
        torch.testing.assert_close(rev[1], triplet[1])
        torch.testing.assert_close(rev[2], triplet[0])

        vflip = RandomVerticalFlipVideo(p=1.0)(triplet)
        torch.testing.assert_close(vflip, torch.flip(triplet, dims=[-2]))

        perm = RandomChannelPermute(p=1.0)(triplet)
        self.assertEqual(perm.shape, triplet.shape)
        # Same permutation applied to all 3 frames: channel means must match frame-to-frame.
        for c in range(3):
            matches = [
                torch.allclose(perm[:, c], triplet[:, src_c])
                for src_c in range(3)
            ]
            self.assertTrue(any(matches))

        photo = RandomPhotometricJitter(brightness=0.25, contrast=0.25, gamma=0.2, p=1.0)(triplet)
        self.assertEqual(photo.shape, triplet.shape)
        self.assertTrue(((photo >= 0.0) & (photo <= 1.0)).all())

        # Inputs-only noise leaves ground-truth midpoint (index 1) untouched.
        noisy = RandomGaussianNoise(std_range=(0.01, 0.02), p=1.0, inputs_only=True)(triplet)
        torch.testing.assert_close(noisy[1], triplet[1])
        self.assertGreater((noisy[0] - triplet[0]).abs().mean().item(), 0.0)

        static = RandomStaticFrame(p=1.0)(triplet)
        torch.testing.assert_close(static[0], triplet[1])
        torch.testing.assert_close(static[1], triplet[1])
        torch.testing.assert_close(static[2], triplet[1])

        septuplet = torch.arange(7, dtype=torch.float32).reshape(7, 1, 1, 1).expand(7, 3, 16, 16)
        tri_det = RandomSeptupletStride(strides=(2,), deterministic_center=True)(septuplet)
        self.assertEqual(tri_det[:, 0, 0, 0].tolist(), [1.0, 3.0, 5.0])
        for _ in range(10):
            tri_rnd = RandomSeptupletStride(strides=(1, 2, 3), deterministic_center=False)(septuplet)
            ids = tri_rnd[:, 0, 0, 0].tolist()
            self.assertEqual(len(ids), 3)
            self.assertEqual(ids[1] - ids[0], ids[2] - ids[1])

    def test_laploss_and_ternary_losses_are_device_safe_and_differentiable(self):
        torch.manual_seed(29)
        pred = torch.rand(2, 3, 32, 32, requires_grad=True)
        gt = torch.rand(2, 3, 32, 32)
        lap = LapLoss()(pred, gt)
        tern = Ternary()(pred, gt)
        self.assertEqual(lap.ndim, 0)
        self.assertEqual(tern.ndim, 0)
        self.assertGreater(lap.item(), 0.0)
        self.assertGreater(tern.item(), 0.0)
        (lap + tern).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad.abs().sum().item(), 0.0)
        # Illumination invariance check: scaling brightness uniformly barely changes Ternary loss vs identical image.
        bright = (gt * 0.5).clamp(0.0, 1.0)
        self.assertLess(Ternary()(gt, bright).item(), Ternary()(gt, torch.rand_like(gt)).item())

    def test_fmr_aware_noise_active_only_in_training_and_preserves_gradients(self):
        torch.manual_seed(41)
        a = torch.rand(1, 3, 16, 24)
        b = torch.rand(1, 3, 16, 24)

        hw = HardwareFlow(fmr_noise_prob=1.0).train()
        hw_pipe = HardwarePipeline(hw).train()
        out_train = hw_pipe.interpolate(a, b)
        out_train.mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in hw.parameters() if p.grad is not None))
        # Exact 12 parameter tensors / 194,224 params unchanged for RTL compatibility.
        self.assertEqual(sum(p.numel() for p in hw.parameters()), 194224)

        # In eval() mode, fmr_noise_prob must have zero effect (deterministic RTL parity).
        hw.eval()
        with torch.no_grad():
            e1 = hw(a, b)
            e2 = hw(a, b)
        torch.testing.assert_close(e1, e2, rtol=0, atol=0)

        flt = flow_estimation(fmr_noise_prob=1.0).train()
        out_f = FIACCELPipeline(flt).interpolate(a, b)
        out_f.mean().backward()
        self.assertTrue(torch.isfinite(flt.enc[0].weight.grad).all())

    def test_lightning_generalization_losses_and_ema_when_available(self):
        try:
            from omegaconf import OmegaConf
            from types import SimpleNamespace
            from unittest.mock import patch
            from training.data.video_data_api import VideoDataset
            from training.lightning import FIACCELModule
        except ImportError:
            self.skipTest("pytorch_lightning/omegaconf/torchmetrics required for FIACCELModule test")

        torch.manual_seed(53)
        batch = VideoDataset(torch.rand(2, 3, 3, 32, 32))
        cfg = OmegaConf.create({
            "training_loop": {
                "metrics_every_n_steps": 1,
                "laploss_weight": 0.25,
                "ternary_weight": 0.15,
                "symmetry_weight": 0.10,
                "ema_decay": 0.9,
                "ema_eval": True,
                "fmr_noise_prob": 0.25,
            }
        })
        module = FIACCELModule(HardwarePipeline(HardwareFlow()), cfg)
        module._trainer = SimpleNamespace(global_step=0)
        self.assertEqual(module.model.flow_estimation.fmr_noise_prob, 0.25)

        with patch.object(module, "log_dict") as log:
            loss = module.training_step(batch, 0)
            loss.backward()
            metrics = log.call_args.args[0]
            self.assertIn("ternary_loss", metrics)
            self.assertIn("symmetry_loss", metrics)
            self.assertIn("total_loss", metrics)

        # Modify live weights, update EMA, and confirm swap/restore works cleanly.
        with torch.no_grad():
            first_param = next(module.model.parameters())
            orig = first_param.clone()
            first_param.add_(1.0)
            live_after = first_param.clone()
            module.update_ema()
            module._apply_ema_weights()
            expected_ema = orig * 0.9 + live_after * 0.1
            torch.testing.assert_close(first_param, expected_ema)
            module._restore_live_weights()
            torch.testing.assert_close(first_param, live_after)

    def test_cached_exact_dtypes_and_fused_symmetry_parity(self):
        torch.manual_seed(61)
        flow = HardwareFlow().eval()
        pipe = HardwarePipeline(flow).eval()
        a = torch.rand(2, 3, 32, 32)
        b = torch.rand(2, 3, 32, 32)
        with torch.no_grad():
            p_fwd = pipe.interpolate(a, b)
            p_rev = pipe.interpolate(b, a)
            both = pipe.interpolate(torch.cat((a, b), 0), torch.cat((b, a), 0))
            b_fwd, b_rev = both.chunk(2, 0)
            torch.testing.assert_close(b_fwd, p_fwd, rtol=0, atol=0)
            torch.testing.assert_close(b_rev, p_rev, rtol=0, atol=0)

            # Force aspp1 weights to extreme +/-128 so exact bound > 2**24 triggers FP64 invalidation.
            layer = flow.get_submodule("aspp1.0")
            self.assertFalse(layer._static_fp32_safe)
            layer.weight.fill_(127.0 / (2 ** layer.shift))
            flow._refresh_exact_dtypes()
            self.assertEqual(layer._bound_cache_dtype, torch.float64)

    def test_x4k_dataset_scene_holdout(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from training.data.x4k import X4K1000FPSTriplet

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "X4K1000FPS"
            for scene in ("006", "008", "043"):
                clip = root / "train" / scene / "clip_a"
                clip.mkdir(parents=True)
                img = Image.new("RGB", (32, 32), color=(120, 80, 40))
                # Write minimal PNGs (>1000 bytes via random pixels) for frames 0..8
                arr = (torch.randint(0, 255, (32, 32, 3), dtype=torch.uint8)).numpy()
                img = Image.fromarray(arr)
                for f in range(9):
                    img.save(clip / f"{f:04d}.png")
            ds = X4K1000FPSTriplet(
                root=root,
                strides=(2, 4),
                samples_per_epoch=5,
                exclude_scenes=("006", "008"),
                min_frames=9,
            )
            self.assertEqual(len(ds.clips), 1)
            self.assertEqual(ds.clips[0].parent.name, "043")
            sample = ds[0]
            self.assertEqual(tuple(sample.shape), (3, 3, 32, 32))

    def test_option2_ab_rmsnorm_and_pixel_flow_scale(self):
        import tempfile
        from pathlib import Path
        from model.hardware_qat import HardwareRMSNorm, integer_synthesis
        from sw.verification.export_weights import export

        # 1. Exhaustively verify priority-encoder log2 on all m in [1, 65535].
        m = torch.arange(1, 65536, dtype=torch.int64)
        e_torch = torch.floor(torch.log2(m.to(torch.float64))).to(torch.int64)
        e_ref = torch.tensor([int(v).bit_length() - 1 for v in range(1, 65536)], dtype=torch.int64)
        torch.testing.assert_close(e_torch, e_ref, rtol=0, atol=0)

        # 2. Exact integer exposure invariance of HardwareRMSNorm across 8x brightness drop.
        norm = HardwareRMSNorm(32, init_gamma=64.0).eval()
        for val in (100.0, 50.0, 25.0, 12.0):
            x = torch.full((1, 32, 4, 4), val)
            y = norm(x)
            self.assertTrue((y == 64.0).all(), f"Expected exact 64 for val={val}, got {y.unique()}")

        # 3. Gradient flow through HardwareRMSNorm + HardwarePipeline(pixel_flow_scale=255).
        torch.manual_seed(71)
        flow = HardwareFlow(use_rmsnorm=True, norm_init_gamma=64.0).train()
        pipe = HardwarePipeline(flow, pixel_flow_scale=255).train()
        a = torch.rand(2, 3, 32, 48)
        b = torch.rand(2, 3, 32, 48)
        out = pipe.interpolate(a, b)
        out.mean().backward()
        self.assertIsNotNone(flow.enc_norm.gamma.grad)
        self.assertIsNotNone(flow.shrink_norm.gamma.grad)
        self.assertTrue(torch.isfinite(flow.enc_norm.gamma.grad).all())
        self.assertTrue(torch.isfinite(flow.shrink_norm.gamma.grad).all())

        # 4. Pixel-fixed-scale synthesis uses scale=255 regardless of W/H.
        prev_u8 = torch.randint(0, 256, (1, 3, 24, 40), dtype=torch.long)
        curr_u8 = torch.randint(0, 256, (1, 3, 24, 40), dtype=torch.long)
        # flow_x = 1024 -> (1024 * 255) >> 8 = 1020 Q8 (~3.98px) regardless of W=40 vs W=256.
        fl = torch.zeros((1, 3, 24, 40), dtype=torch.long)
        fl[:, 0] = 1024
        syn_255 = integer_synthesis(prev_u8, curr_u8, fl, flow_scale=255)
        syn_norm = integer_synthesis(prev_u8, curr_u8, fl, flow_scale=0)
        self.assertFalse(torch.equal(syn_255, syn_norm))

        # 5. Export & reload round-trip with norm_layers (194,236 + 96 = 194,332 records).
        flow.eval()
        doc = flow.export_document(pixel_flow_scale=255)
        self.assertIn("norm_layers", doc)
        self.assertEqual(doc["pixel_flow_scale"], 255)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "hw_ab"
            count = export(doc, out_dir)
            self.assertEqual(count, 194236 + 96)
            (out_dir / "quantized_model.json").write_text(
                __import__("json").dumps(doc)
            )
            reloaded = HardwareFlow(initial_mapping=str(out_dir / "quantized_model.json"), use_rmsnorm=None).eval()
            self.assertTrue(reloaded.use_rmsnorm)
            with torch.no_grad():
                torch.testing.assert_close(flow(a, b), reloaded(a, b), rtol=0, atol=0)

        # 6. Full Option 2 (A + B + C): per-channel INT16 bias + RMSNorm + pixel_flow_scale=255.
        flow_abc = HardwareFlow(use_rmsnorm=True, use_bias=True, norm_init_gamma=64.0).train()
        with torch.no_grad():
            for n in ("enc.0", "dec.0", "output.0"):
                mod = flow_abc.get_submodule(n)
                mod.bias.uniform_(-2.0, 2.0)
        pipe_abc = HardwarePipeline(flow_abc, pixel_flow_scale=255).train()
        out_abc = pipe_abc.interpolate(a, b)
        out_abc.mean().backward()
        self.assertIsNotNone(flow_abc.enc[0].bias.grad)
        self.assertIsNotNone(flow_abc.output[0].bias.grad)
        self.assertTrue(torch.isfinite(flow_abc.output[0].bias.grad).all())
        flow_abc.eval()
        doc_abc = flow_abc.export_document(pixel_flow_scale=255)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "hw_abc"
            count_abc = export(doc_abc, out_dir)
            # 194,236 (weights+shifts) + 96 (norm gamma) + 435*2 (int16 bias lo/hi) = 195,202
            self.assertEqual(count_abc, 194236 + 96 + 870)
            (out_dir / "quantized_model.json").write_text(__import__("json").dumps(doc_abc))
            reloaded_abc = HardwareFlow(
                initial_mapping=str(out_dir / "quantized_model.json"),
                use_rmsnorm=None,
                use_bias=None,
            ).eval()
            self.assertTrue(reloaded_abc.use_rmsnorm and reloaded_abc.use_bias)
            with torch.no_grad():
                torch.testing.assert_close(flow_abc(a, b), reloaded_abc(a, b), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
