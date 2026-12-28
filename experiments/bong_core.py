"""Core Best-of-N Guidance (BoNG) and RS-BoNG components (zero-touch repo integration).

Implements BoNG (Kim et al., NeurIPS 2026, arXiv:2610.05108) and its randomized-smoothing
variant RS-BoNG via a `DDIMScheduler` subclass (`BoNGDDIMScheduler`), leaving all original
files in the repository untouched.

Key design guarantees:
- Mathematical parity with `aailab-kaist/BoNG` (0-based step window `[t_start, t_end)`,
  epsilon prediction Tweedie estimate, asymmetric guidance toward `x0_hat[best_idx]`).
- Isolated `torch.Generator` for pixel-space Gaussian perturbations so RS-BoNG never
  mutates the global RNG stream of DDPM sampling.
- Sequential loop over Monte Carlo samples M (+0 extra peak VRAM).
- Safe FP32 VAE upcasting and chunked decoding for SDXL (`force_upcast=True`).
"""
from dataclasses import dataclass, field
import functools
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch


@dataclass
class BoNGConfig:
    """Configuration for BoNG / RS-BoNG guidance attached to `BoNGDDIMScheduler`."""

    enabled: bool = True
    scale: float = 6.0
    t_start: int = 40
    t_end: int = 44
    use_smoothing: bool = False
    sigma: float = 0.25
    num_mc_samples: int = 4
    noise_mode: str = "independent_iid"
    log_diagnostics: bool = False
    guidance_reward_fn: str = "ImageReward"

    def __post_init__(self) -> None:
        if self.noise_mode not in ("independent_iid", "coupled_crn"):
            raise ValueError(
                f"noise_mode must be 'independent_iid' or 'coupled_crn', got {self.noise_mode!r}"
            )
        if int(self.num_mc_samples) < 1:
            raise ValueError(f"num_mc_samples must be >= 1, got {self.num_mc_samples}")
        if float(self.sigma) < 0.0:
            raise ValueError(f"sigma must be >= 0.0, got {self.sigma}")
        if not (0 <= int(self.t_start) <= int(self.t_end)):
            raise ValueError(
                f"Invalid window [t_start, t_end) = [{self.t_start}, {self.t_end}); "
                "require 0 <= t_start <= t_end."
            )
        self.t_start = int(self.t_start)
        self.t_end = int(self.t_end)
        self.num_mc_samples = int(self.num_mc_samples)
        self.scale = float(self.scale)
        self.sigma = float(self.sigma)


@dataclass
class BoNGDiagnostics:
    """Per-prompt tracker for BoNG / RS-BoNG anchor selection, flips, and switches."""

    steps: List[Dict[str, Any]] = field(default_factory=list)
    _prev_best_idx: Optional[int] = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        self.steps.clear()
        self._prev_best_idx = None

    def record_step(
        self,
        *,
        step_idx: int,
        timestep: int,
        used_rewards: torch.Tensor,
        best_idx: int,
        raw_rewards: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        used_list = [float(x) for x in used_rewards.detach().float().cpu().tolist()]
        best_idx_int = int(best_idx)

        raw_list: Optional[List[float]] = None
        raw_best_idx: Optional[int] = None
        anchor_flipped: Optional[bool] = None
        raw_gap_at_flip: Optional[float] = None

        if raw_rewards is not None:
            raw_list = [float(x) for x in raw_rewards.detach().float().cpu().tolist()]
            raw_best_idx = int(torch.argmax(raw_rewards).item())
            anchor_flipped = best_idx_int != raw_best_idx
            raw_gap_at_flip = (
                float(raw_list[raw_best_idx] - raw_list[best_idx_int])
                if anchor_flipped
                else 0.0
            )

        if self._prev_best_idx is None:
            anchor_switched_from_prev: Optional[bool] = None
        else:
            anchor_switched_from_prev = best_idx_int != self._prev_best_idx
        self._prev_best_idx = best_idx_int

        rec: Dict[str, Any] = {
            "step_idx": int(step_idx),
            "timestep": int(timestep),
            "used_rewards": used_list,
            "best_idx": best_idx_int,
            "raw_rewards": raw_list,
            "raw_best_idx": raw_best_idx,
            "anchor_flipped": anchor_flipped,
            "raw_gap_at_flip": raw_gap_at_flip,
            "anchor_switched_from_prev": anchor_switched_from_prev,
        }
        self.steps.append(rec)
        return rec

    def summary(self) -> Dict[str, Any]:
        n_steps = len(self.steps)
        flip_flags = [s["anchor_flipped"] for s in self.steps if s["anchor_flipped"] is not None]
        flip_count = sum(1 for f in flip_flags if f)
        any_step_flipped = flip_count > 0 if flip_flags else None
        flip_rate = float(flip_count / len(flip_flags)) if flip_flags else None

        flip_gaps = [
            float(s["raw_gap_at_flip"])
            for s in self.steps
            if s["anchor_flipped"] is True and s["raw_gap_at_flip"] is not None
        ]
        mean_raw_gap_at_flip = float(sum(flip_gaps) / len(flip_gaps)) if flip_gaps else 0.0

        switch_flags = [
            s["anchor_switched_from_prev"]
            for s in self.steps
            if s["anchor_switched_from_prev"] is not None
        ]
        switch_count = sum(1 for f in switch_flags if f)
        switch_transitions = len(switch_flags)
        switch_rate = float(switch_count / switch_transitions) if switch_transitions > 0 else None

        return {
            "num_guided_steps": n_steps,
            "flip_count": flip_count if flip_flags else None,
            "any_step_flipped": any_step_flipped,
            "flip_rate": flip_rate,
            "switch_count": switch_count,
            "switch_transitions": switch_transitions,
            "switch_rate": switch_rate,
            "mean_raw_gap_at_flip": mean_raw_gap_at_flip if flip_flags else None,
            "best_indices": [s["best_idx"] for s in self.steps],
            "raw_best_indices": [s["raw_best_idx"] for s in self.steps] if flip_flags else None,
            "steps": list(self.steps),
        }


def make_bong_generator(seed: int, prompt_idx: int, device: Any) -> torch.Generator:
    """Create a deterministic, isolated `torch.Generator` for RS-BoNG noise draws."""
    dev = torch.device(device)
    gen_seed = (int(seed) * 1000003 + int(prompt_idx) * 9176 + 1337) & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator(device=dev)
    gen.manual_seed(gen_seed)
    return gen


def default_bong_hparams(
    model_name: str,
    num_inference_steps: int,
    eta: float,
) -> Tuple[float, int, int]:
    """Return `(bong_scale, bong_t_start, bong_t_end)` matching BoNG paper Section B.2."""
    is_xl = "xl" in str(model_name).lower()
    is_ddpm = float(eta) > 0.0 or int(num_inference_steps) >= 80
    if is_xl:
        return (4.0, 24, 28) if is_ddpm else (4.0, 20, 22)
    return (6.0, 40, 44) if is_ddpm else (6.0, 21, 23)


@torch.inference_mode()
def compute_bong_rewards(
    x_img: torch.Tensor,
    reward_fn: Callable[[torch.Tensor], Any],
    *,
    use_smoothing: bool,
    sigma: float,
    num_mc_samples: int,
    noise_mode: str = "independent_iid",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Compute raw or Monte Carlo pixel-smoothed rewards sequentially (+0 peak VRAM).

    Args:
        x_img: Decoded image tensor `[N, 3, H, W]` nominally in `[-1, 1]`.
        reward_fn: Maps tensor `[N, 3, H, W]` -> sequence/tensor of `N` scalar rewards.
        use_smoothing: Enable Gaussian randomized smoothing when True and `sigma > 0`.
        sigma: Pixel-space Gaussian noise std.
        num_mc_samples: Number of MC perturbations `M`.
        noise_mode: `"independent_iid"` or `"coupled_crn"`.
        generator: Isolated `torch.Generator` so smoothing never shifts global RNG.
    """
    n_particles = x_img.shape[0]
    if (not use_smoothing) or float(sigma) <= 0.0:
        raw = reward_fn(x_img)
        return torch.as_tensor(raw, device=x_img.device, dtype=torch.float32).reshape(n_particles)

    if noise_mode not in ("independent_iid", "coupled_crn"):
        raise ValueError(
            f"noise_mode must be 'independent_iid' or 'coupled_crn', got {noise_mode!r}"
        )
    m_samples = int(num_mc_samples)
    if m_samples < 1:
        raise ValueError(f"num_mc_samples must be >= 1, got {num_mc_samples}")

    sigma_f = float(sigma)
    rows: List[torch.Tensor] = []
    for _ in range(m_samples):
        if noise_mode == "coupled_crn":
            u = torch.randn(
                (1, *x_img.shape[1:]),
                generator=generator,
                device=x_img.device,
                dtype=x_img.dtype,
            )
        else:
            u = torch.randn(
                x_img.shape,
                generator=generator,
                device=x_img.device,
                dtype=x_img.dtype,
            )
        noisy = (x_img + sigma_f * u).clamp(-1.0, 1.0)
        r_m = reward_fn(noisy)
        rows.append(
            torch.as_tensor(r_m, device=x_img.device, dtype=torch.float32).reshape(n_particles)
        )
    return torch.stack(rows, dim=0).mean(dim=0)


@torch.inference_mode()
def decode_x0_latents(
    pipe: Any,
    x0_hat: torch.Tensor,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Decode Tweedie clean latents `[N, C, h, w]` to images `[N, 3, H, W]`.

    Matches `fkd_diffusers/fkd_pipeline_sdxl.py` (`force_upcast=True` FP32 VAE decode
    with chunking and restoring FP16 afterward) while remaining fast on SD 1.5.
    """
    vae = pipe.vae
    needs_upcasting = (
        hasattr(pipe, "upcast_vae")
        and vae.dtype == torch.float16
        and bool(getattr(vae.config, "force_upcast", False))
    )

    if needs_upcasting:
        pipe.upcast_vae()
        vae_dtype = next(iter(vae.post_quant_conv.parameters())).dtype
        effective_chunk = 1 if chunk_size is None else max(1, int(chunk_size))
    else:
        vae_dtype = vae.dtype
        effective_chunk = x0_hat.shape[0] if chunk_size is None else max(1, int(chunk_size))

    latents = x0_hat.to(dtype=vae_dtype)

    has_latents_mean = (
        hasattr(vae.config, "latents_mean") and vae.config.latents_mean is not None
    )
    has_latents_std = (
        hasattr(vae.config, "latents_std") and vae.config.latents_std is not None
    )
    scaling_factor = float(vae.config.scaling_factor)
    if has_latents_mean and has_latents_std:
        latents_mean = (
            torch.tensor(vae.config.latents_mean)
            .view(1, latents.shape[1], 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents_std = (
            torch.tensor(vae.config.latents_std)
            .view(1, latents.shape[1], 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents * latents_std / scaling_factor + latents_mean
    else:
        latents = latents / scaling_factor

    try:
        chunks = []
        for start in range(0, latents.shape[0], effective_chunk):
            chunk = latents[start : start + effective_chunk]
            chunks.append(vae.decode(chunk, return_dict=False)[0])
        image = torch.cat(chunks, dim=0)
    finally:
        if needs_upcasting:
            vae.to(dtype=torch.float16)

    return image


def make_bong_ddim_scheduler_cls(base_cls: type) -> type:
    """Create a `BoNGDDIMScheduler` subclass wrapping any DDIM-compatible scheduler class."""

    class _BoNGDDIMScheduler(base_cls):
        """DDIMScheduler subclass injecting BoNG / RS-BoNG immediately before `super().step`."""

        def attach_bong(
            self,
            *,
            config: BoNGConfig,
            decode_fn: Callable[[torch.Tensor], torch.Tensor],
            reward_fn: Callable[[torch.Tensor], Any],
            generator: Optional[torch.Generator] = None,
            diagnostics: Optional[BoNGDiagnostics] = None,
        ) -> None:
            self._bong_config = config
            self._bong_decode_fn = decode_fn
            self._bong_reward_fn = reward_fn
            self._bong_generator = generator
            self._bong_diagnostics = diagnostics
            self._bong_step_idx = 0

        def detach_bong(self) -> None:
            self._bong_config = None
            self._bong_decode_fn = None
            self._bong_reward_fn = None
            self._bong_generator = None
            self._bong_diagnostics = None
            self._bong_step_idx = 0

        @functools.wraps(base_cls.set_timesteps)
        def set_timesteps(self, *args, **kwargs):
            out = super().set_timesteps(*args, **kwargs)
            self._bong_step_idx = 0
            diag = getattr(self, "_bong_diagnostics", None)
            if diag is not None:
                diag.reset()
            return out

        @functools.wraps(base_cls.step)
        def step(self, model_output, timestep, sample, *args, **kwargs):
            step_idx = int(getattr(self, "_bong_step_idx", 0))
            self._bong_step_idx = step_idx + 1

            cfg: Optional[BoNGConfig] = getattr(self, "_bong_config", None)
            if (
                cfg is not None
                and cfg.enabled
                and cfg.scale > 0.0
                and (cfg.t_start <= step_idx < cfg.t_end)
            ):
                pred_type = getattr(self.config, "prediction_type", "epsilon")
                if pred_type != "epsilon":
                    raise NotImplementedError(
                        "BoNG guidance currently supports prediction_type='epsilon' only, "
                        f"but the scheduler reports '{pred_type}'."
                    )

                t_int = int(timestep.item()) if torch.is_tensor(timestep) else int(timestep)
                alpha_prod_t = self.alphas_cumprod[t_int].to(
                    device=sample.device, dtype=torch.float32
                )
                sqrt_alpha = torch.sqrt(alpha_prod_t)
                sigma_t = torch.sqrt((1.0 - alpha_prod_t).clamp(min=1e-12))

                sample_fp32 = sample.float()
                model_out_fp32 = model_output.float()
                x0_hat_fp32 = (sample_fp32 - sigma_t * model_out_fp32) / sqrt_alpha

                x_img = self._bong_decode_fn(x0_hat_fp32.to(sample.dtype))
                used_rewards = compute_bong_rewards(
                    x_img,
                    self._bong_reward_fn,
                    use_smoothing=cfg.use_smoothing,
                    sigma=cfg.sigma,
                    num_mc_samples=cfg.num_mc_samples,
                    noise_mode=cfg.noise_mode,
                    generator=self._bong_generator,
                )

                diag: Optional[BoNGDiagnostics] = getattr(self, "_bong_diagnostics", None)
                raw_rewards: Optional[torch.Tensor] = None
                if cfg.log_diagnostics and diag is not None:
                    if (not cfg.use_smoothing) or cfg.sigma <= 0.0:
                        raw_rewards = used_rewards
                    else:
                        raw_rewards = compute_bong_rewards(
                            x_img,
                            self._bong_reward_fn,
                            use_smoothing=False,
                            sigma=0.0,
                            num_mc_samples=1,
                        )

                best_idx = int(torch.argmax(used_rewards).item())
                delta_x0 = x0_hat_fp32[best_idx : best_idx + 1] - x0_hat_fp32
                guidance = sqrt_alpha * float(cfg.scale) * (delta_x0 / sigma_t)
                model_output = (model_out_fp32 - guidance).to(model_output.dtype)

                if diag is not None:
                    diag.record_step(
                        step_idx=step_idx,
                        timestep=t_int,
                        used_rewards=used_rewards,
                        best_idx=best_idx,
                        raw_rewards=raw_rewards,
                    )

            return super().step(model_output, timestep, sample, *args, **kwargs)

    _BoNGDDIMScheduler.__name__ = f"BoNG{base_cls.__name__}"
    _BoNGDDIMScheduler.__qualname__ = _BoNGDDIMScheduler.__name__
    return _BoNGDDIMScheduler


try:
    from diffusers import DDIMScheduler as _DiffusersDDIMScheduler

    BoNGDDIMScheduler = make_bong_ddim_scheduler_cls(_DiffusersDDIMScheduler)
except ImportError:  # pragma: no cover - local CPU envs without diffusers
    BoNGDDIMScheduler = None
