from typing import Any, Dict, List, Optional, Tuple, Union
import hydra
import pytorch_lightning
import torch
import torch.nn.functional as F
import torch.nn as nn
from training.data.video_data_api import VideoData
from model.pipeline import FIACCELPipeline
from omegaconf import DictConfig
from torch import Tensor
from torchmetrics.functional.image import peak_signal_noise_ratio
from training.utils.hydra_tools import OmegaConf  # ! Needed for resolvets to take effect
from model.loss import LapLoss, Ternary


class FIACCELModule(pytorch_lightning.LightningModule):
    """Encapsulates model + loss + optimizer + metrics in a PL module"""

    def __init__(self, model: FIACCELPipeline, cfg: DictConfig) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=['model'])
        self.model = model
        self.cfg_optim = getattr(cfg, "optim", None)
        self.cfg_scheduler = getattr(cfg, "scheduler", None)
        loop_cfg = getattr(cfg, "training_loop", None)
        self.lr_annealing_frequency = getattr(loop_cfg, "lr_annealing_frequency", None)
        self.laploss = LapLoss()
        self.ternary = Ternary()
        self.L1_loss = nn.L1Loss()
        self.metrics_every_n_steps = int(getattr(loop_cfg, "metrics_every_n_steps", 1))
        if self.metrics_every_n_steps < 1:
            raise ValueError("metrics_every_n_steps must be positive")

        # Optional RTL-unchanged generalization regularization weights (default 0.0 keeps pure-L1 parity).
        self.laploss_weight = float(getattr(loop_cfg, "laploss_weight", 0.0))
        self.ternary_weight = float(getattr(loop_cfg, "ternary_weight", 0.0))
        self.symmetry_weight = float(getattr(loop_cfg, "symmetry_weight", 0.0))
        self.ema_decay = float(getattr(loop_cfg, "ema_decay", 0.0))
        self.ema_eval = bool(getattr(loop_cfg, "ema_eval", self.ema_decay > 0.0))
        self.fmr_noise_prob = float(getattr(loop_cfg, "fmr_noise_prob", 0.0))
        for name, val in (
            ("laploss_weight", self.laploss_weight),
            ("ternary_weight", self.ternary_weight),
            ("symmetry_weight", self.symmetry_weight),
        ):
            if val < 0.0:
                raise ValueError(f"{name} must be non-negative; got {val}")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1); got {self.ema_decay}")
        if not 0.0 <= self.fmr_noise_prob <= 1.0:
            raise ValueError(f"fmr_noise_prob must be in [0, 1]; got {self.fmr_noise_prob}")
        if self.fmr_noise_prob > 0.0 and hasattr(self.model, "flow_estimation"):
            self.model.flow_estimation.fmr_noise_prob = self.fmr_noise_prob

        self._ema_state: Optional[Dict[str, Tensor]] = None
        self._ema_backup: Optional[Dict[str, Tensor]] = None
        if self.ema_decay > 0.0:
            self._ema_state = {
                name: param.detach().clone()
                for name, param in self.model.named_parameters()
                if param.requires_grad
            }

    @torch.no_grad()
    def update_ema(self) -> None:
        if self._ema_state is None:
            return
        decay = self.ema_decay
        for name, param in self.model.named_parameters():
            if name in self._ema_state:
                shadow = self._ema_state[name]
                if shadow.device != param.device or shadow.dtype != param.dtype:
                    shadow = shadow.to(device=param.device, dtype=param.dtype)
                    self._ema_state[name] = shadow
                shadow.mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    @torch.no_grad()
    def _apply_ema_weights(self) -> None:
        if not self.ema_eval or self._ema_state is None or self._ema_backup is not None:
            return
        backup: Dict[str, Tensor] = {}
        for name, param in self.model.named_parameters():
            if name in self._ema_state:
                backup[name] = param.detach().clone()
                param.copy_(self._ema_state[name].to(device=param.device, dtype=param.dtype))
        self._ema_backup = backup

    @torch.no_grad()
    def _restore_live_weights(self) -> None:
        if self._ema_backup is None:
            return
        for name, param in self.model.named_parameters():
            if name in self._ema_backup:
                param.copy_(self._ema_backup[name].to(device=param.device, dtype=param.dtype))
        self._ema_backup = None

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        self.update_ema()

    def on_validation_epoch_start(self) -> None:
        self._apply_ema_weights()

    def on_validation_epoch_end(self) -> None:
        self._restore_live_weights()

    def on_test_epoch_start(self) -> None:
        self._apply_ema_weights()

    def on_test_epoch_end(self) -> None:
        self._restore_live_weights()

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if self._ema_state is not None:
            checkpoint["fiaccel_ema_state"] = {
                k: v.detach().cpu() for k, v in self._ema_state.items()
            }

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        saved = checkpoint.get("fiaccel_ema_state")
        if saved is not None and self.ema_decay > 0.0:
            self._ema_state = {k: v.clone() for k, v in saved.items()}

    def forward(self, batch: VideoData) -> Tensor:
        return self.model(batch)

    def training_step(
        self, batch, batch_idx: int
    ) -> Tensor:
        images = batch.video_tensor
        gt = images[:, 1]
        if self.symmetry_weight > 0.0:
            # Fuse forward (I0->I2) and reverse (I2->I0) into one 2B forward pass:
            # doubles GPU GEMM batch size, halves kernel launches, and keeps DDP static-graph clean.
            img0, img1 = images[:, 0], images[:, 2]
            both_pred = self.model.interpolate(
                torch.cat((img0, img1), dim=0),
                torch.cat((img1, img0), dim=0),
            )
            pred, pred_rev = both_pred.chunk(2, dim=0)
        else:
            pred = self(batch)
            pred_rev = None

        l1_loss = self.L1_loss(pred, gt)
        total_loss = l1_loss
        lap_loss = None
        tern_loss = None
        sym_loss = None
        if self.laploss_weight > 0.0:
            lap_loss = self.laploss(pred, gt)
            total_loss = total_loss + self.laploss_weight * lap_loss
        if self.ternary_weight > 0.0:
            tern_loss = self.ternary(pred, gt)
            total_loss = total_loss + self.ternary_weight * tern_loss
        if pred_rev is not None:
            sym_loss = self.L1_loss(pred, pred_rev)
            total_loss = total_loss + self.symmetry_weight * sym_loss

        # Compute expensive diagnostics only at logging steps.
        if (self.global_step + 1) % self.metrics_every_n_steps == 0:
            with torch.no_grad():
                metrics = {
                    "mse_loss": F.mse_loss(pred, gt),
                    "l1_loss": l1_loss.detach(),
                    "laploss": lap_loss.detach() if lap_loss is not None else self.laploss(pred, gt),
                    "PSNR": peak_signal_noise_ratio(
                        pred, gt, data_range=1.0, dim=(1, 2, 3)
                    ),
                    "PSNR_int": peak_signal_noise_ratio(
                        (pred * 255 + 0.5).to(torch.uint8),
                        (gt * 255 + 0.5).to(torch.uint8),
                        data_range=255, dim=(1, 2, 3),
                    ),
                }
                if tern_loss is not None:
                    metrics["ternary_loss"] = tern_loss.detach()
                if sym_loss is not None:
                    metrics["symmetry_loss"] = sym_loss.detach()
                if self.laploss_weight > 0.0 or self.ternary_weight > 0.0 or self.symmetry_weight > 0.0:
                    metrics["total_loss"] = total_loss.detach()
                self.log_dict(
                    metrics,
                    sync_dist=True, on_step=True, on_epoch=False,
                    batch_size=gt.shape[0],
                )
        return total_loss

    def validation_step(self, batch, batch_idx) -> None:
        pred = self(batch)
        gt = batch.video_tensor[:, 1]

        self.log_dict(
            {
                "mse_loss": F.mse_loss(pred, gt),
                "val_PSNR": peak_signal_noise_ratio(
                    pred, gt, data_range=1.0, dim=(1, 2, 3)
                ),
                "val_PSNR_int": peak_signal_noise_ratio(
                    (pred * 255 + 0.5).to(torch.uint8),
                    (gt * 255 + 0.5).to(torch.uint8),
                    data_range=255,
                    dim=(1, 2, 3),
                ),
            },
            sync_dist=True, on_step=False, on_epoch=True,
            batch_size=gt.shape[0],
        )

    def test_step(
        self,
        batch: VideoData,
        batch_idx: int,
        run_fwd: bool = True,
    ):
        B, T, C, H, W = batch.shape
        assert B == 1, "Metrics calculation only supported for batch size 1."
        assert self.training is False

        with torch.no_grad():
            
            imgs=batch.video_tensor
            B, T, C, H, W = imgs.shape
            img0,gt,img1 = imgs[:, 0,...],imgs[:,1,...],imgs[:, 2,...]
            video_ref_uint8 = (gt * 255 + 0.5).to(torch.uint8)
            pred = self.model.inference(batch)
            
            # PSNR
            # caveat: real compression people use YCbCr
            recon_uint8 = (pred * 255 + 0.5).to(torch.uint8)
            psnr = peak_signal_noise_ratio(
                recon_uint8, video_ref_uint8, data_range=255
            ).item()
  
            print(psnr)
            self.log_dict(
                {f"psnr_int": psnr, 
                 },
                sync_dist=True,
            )
        return psnr

    def configure_optimizers(
        self,
    ) -> Union[
        torch.optim.Optimizer,  # Single optimizer
        Tuple[torch.optim.Optimizer, torch.optim.Optimizer],  # Tuple or list of optim
        List[torch.optim.Optimizer],
        dict,  # "optimizer" key, and (optionally) an "lr_scheduler"
        Any,  # 2 lists: first with optimizers, second has LR schedulers; or Tuple[Dict]
    ]:
        # PL allows return type to be tuple/list/dict/two lists/tuple of dicts/None
        model_params = (
            p
            for n, p in self.named_parameters()
            if not n.endswith(".quantiles") and p.requires_grad
        )

        optim_kwargs = {"params": model_params}
        if bool(self.cfg_optim.get("fused", False)) and not next(self.model.parameters()).is_cuda:
            optim_kwargs["fused"] = False
        base_optim = hydra.utils.instantiate(self.cfg_optim, **optim_kwargs)
        base_scheduler = hydra.utils.instantiate(
            self.cfg_scheduler, optimizer=base_optim
        )
        scheduler = {
            "scheduler": base_scheduler,
            "interval": "step",
            "frequency": self.lr_annealing_frequency,
        }
        return {"optimizer": base_optim, "lr_scheduler": scheduler}
