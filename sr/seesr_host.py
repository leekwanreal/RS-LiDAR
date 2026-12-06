"""SeeSR host for RS-TTA super-resolution experiments (runs in SeeSR's own environment: torch 2.0.1, diffusers 0.21).

Loads SeeSR exactly as `test_seesr.py` (third_party/SeeSR, pinned commit): SD-2-base text encoder / VAE, SeeSR UNet
and ControlNet in fp16, DDPMScheduler (50 steps), RAM tagging with the DAPE weights, LR-embedding start ("lr"),
CFG 5.5, added/negative prompts and adain colour fix. Test-time hooks are attached by wrapping the scheduler at run
time (SeeSR files are not modified):
  * LiDAR guidance on the noise prediction for t > t_end (same formula as fkd_pipeline_sd.get_sample_guide, via
    lidar_guidance_core.lidar_delta_eps with alpha = sqrt(abar_t), sigma = sqrt(1 - abar_t));
  * SMC resampling of the particles of one image on the reward of the decoded Tweedie estimate x0_hat.
SeeSR must be importable (`add_seesr_path`, which also makes its relative imports work).
"""
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
import torch


def add_seesr_path(root: Optional[str] = None) -> str:
    root = root or os.environ.get("SEESR_ROOT") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "third_party", "SeeSR")
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


@dataclass
class SRLidarHook:
    cands: torch.Tensor          # [K, 4, h, w] lookahead latents (VAE-scaled)
    scores: torch.Tensor         # [K]
    lam: float
    scale: float
    t_end: int = 200             # guidance active while the timestep t > t_end (as in the paper's SD pipeline)


@dataclass
class SRSMCHook:
    score_fn: Callable[[torch.Tensor, int], torch.Tensor]   # (images in [-1, 1] [n, 3, H, W], loop index) -> [n]
    lam: float
    resample_idx: List[int] = field(default_factory=lambda: [10, 15, 20, 25, 30, 35, 40])
    generator: Optional[torch.Generator] = None
    r_prev: Optional[torch.Tensor] = None
    n_resamples: int = 0


class HookedScheduler:
    """Proxy around a diffusers scheduler: intercepts `step` to apply LiDAR guidance and SMC resampling."""

    def __init__(self, inner, vae, lidar: Optional[SRLidarHook] = None, smc: Optional[SRSMCHook] = None):
        self.__dict__["_inner"] = inner
        self.__dict__["_vae"] = vae
        self.__dict__["lidar"] = lidar
        self.__dict__["smc"] = smc
        self.__dict__["_i"] = 0

    def __getattr__(self, name):
        return getattr(self.__dict__["_inner"], name)

    def __setattr__(self, name, value):
        if name in ("lidar", "smc", "_i"):
            self.__dict__[name] = value
        else:
            setattr(self.__dict__["_inner"], name, value)

    def set_timesteps(self, *a, **k):
        self.__dict__["_i"] = 0
        return self._inner.set_timesteps(*a, **k)

    def step(self, model_output, timestep, sample, generator=None, return_dict=True):
        """Explicit `generator` parameter: the pipeline inspects this signature to decide whether to pass the
        per-sample generators (prepare_extra_step_kwargs); DDPM noise must come from them (common random numbers)."""
        from lidar_guidance_core import lidar_delta_eps
        inner = self._inner
        t = int(timestep)
        abar = float(inner.alphas_cumprod[t])
        a, s = abar ** 0.5, (1 - abar) ** 0.5
        if self.lidar is not None and t > self.lidar.t_end and self.lidar.scale != 0.0:
            d = lidar_delta_eps(sample, self.lidar.cands.to(sample.device), self.lidar.scores.to(sample.device),
                                self.lidar.lam, a, s)
            model_output = model_output - self.lidar.scale * d.to(model_output.dtype)
        if self.smc is not None and self._i in self.smc.resample_idx:
            x0 = (sample.float() - s * model_output.float()) / a
            with torch.no_grad():
                img = self._vae.decode((x0 / self._vae.config.scaling_factor).to(self._vae.dtype),
                                       return_dict=False)[0].float().clamp(-1, 1)
            r = self.smc.score_fn(img, self._i).float().reshape(-1)
            if self.smc.r_prev is None:
                self.smc.r_prev = torch.zeros_like(r)
            logw = self.smc.lam * (r - self.smc.r_prev.to(r.device))
            w = torch.exp(logw - logw.max())
            idx = torch.multinomial(w, w.shape[0], replacement=True, generator=self.smc.generator)
            sample, model_output = sample[idx.to(sample.device)], model_output[idx.to(sample.device)]
            self.smc.r_prev = r[idx]
            self.smc.n_resamples += 1
        self.__dict__["_i"] = self._i + 1
        import inspect
        kw = {"return_dict": return_dict}
        if "generator" in inspect.signature(inner.step).parameters:
            kw["generator"] = generator
        return inner.step(model_output, timestep, sample, **kw)


class SeeSRHost:
    def __init__(self, seesr_root: str, seesr_model_path: str, sd_path: str, ram_path: str, ram_ft_path: str,
                 device: str = "cuda", xformers: bool = False, vae_decoder_tiled_size: int = 224,
                 vae_encoder_tiled_size: int = 1024):
        add_seesr_path(seesr_root)
        from diffusers import AutoencoderKL, DDPMScheduler, DPMSolverMultistepScheduler
        from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer
        from models.controlnet import ControlNetModel
        from models.unet_2d_condition import UNet2DConditionModel
        from pipelines.pipeline_seesr import StableDiffusionControlNetPipeline
        from ram.models.ram_lora import ram
        self.device = device
        dt = torch.float16
        self.ddpm = DDPMScheduler.from_pretrained(sd_path, subfolder="scheduler")
        self.dpm = DPMSolverMultistepScheduler.from_config(self.ddpm.config)
        te = CLIPTextModel.from_pretrained(sd_path, subfolder="text_encoder")
        tok = CLIPTokenizer.from_pretrained(sd_path, subfolder="tokenizer")
        vae = AutoencoderKL.from_pretrained(sd_path, subfolder="vae")
        fe = CLIPImageProcessor.from_pretrained(f"{sd_path}/feature_extractor")
        unet = UNet2DConditionModel.from_pretrained(seesr_model_path, subfolder="unet")
        cn = ControlNetModel.from_pretrained(seesr_model_path, subfolder="controlnet")
        for m in (vae, te, unet, cn):
            m.requires_grad_(False)
        if xformers:
            unet.enable_xformers_memory_efficient_attention()
            cn.enable_xformers_memory_efficient_attention()
        self.pipe = StableDiffusionControlNetPipeline(vae=vae, text_encoder=te, tokenizer=tok, feature_extractor=fe,
                                                      unet=unet, controlnet=cn, scheduler=self.ddpm,
                                                      safety_checker=None, requires_safety_checker=False)
        self.pipe._init_tiled_vae(encoder_tile_size=vae_encoder_tiled_size, decoder_tile_size=vae_decoder_tiled_size)
        for m in (te, vae, unet, cn):
            m.to(device, dtype=dt)
        self.tagger = ram(pretrained=ram_path, pretrained_condition=ram_ft_path, image_size=384, vit="swin_l")
        self.tagger.eval().to(device)

    # ---------------------------------------------------------------- test_seesr.py preprocessing
    def prepare(self, lr_pil, prompt: str = "", added_prompt: str = "clean, high-resolution, 8k",
                negative_prompt: str = "dotted, noise, blur, lowres, smooth", upscale: int = 4, process_size: int = 512):
        from torchvision import transforms
        from ram import inference_ram as inference
        lq = transforms.ToTensor()(lr_pil).unsqueeze(0).to(self.device)
        lq = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(
            transforms.Resize((384, 384))(lq))
        res = inference(lq, self.tagger)
        ram_states = self.tagger.generate_image_embeds(lq)
        text = f"{res[0]}, {prompt}," + added_prompt
        ow, oh = lr_pil.size
        img = lr_pil
        if ow < process_size // upscale or oh < process_size // upscale:
            sc = (process_size // upscale) / min(ow, oh)
            img = img.resize((int(sc * ow), int(sc * oh)))
        img = img.resize((img.size[0] * upscale, img.size[1] * upscale))
        img = img.resize((img.size[0] // 8 * 8, img.size[1] // 8 * 8))
        return dict(prompt=text, negative_prompt=negative_prompt, ram=ram_states, cond=img,
                    out_size=(ow * upscale, oh * upscale))

    def _finish(self, pil_images, prep):
        from utils.wavelet_color_fix import adain_color_fix
        return [adain_color_fix(im, prep["cond"]).resize(prep["out_size"]) for im in pil_images]

    @torch.no_grad()
    def generate(self, prep, generators: List[torch.Generator], steps: int = 50, solver: str = "ddpm",
                 guidance_scale: float = 5.5, lidar: Optional[SRLidarHook] = None, smc: Optional[SRSMCHook] = None,
                 return_latents: bool = False):
        """Generate len(generators) samples for one LR image (one generator per sample).

        Returns (list of final PIL images after colour fix and resize, latents [n, 4, h, w] or None).
        """
        n = len(generators)
        inner = self.ddpm if solver == "ddpm" else self.dpm
        sched = HookedScheduler(inner, self.pipe.vae, lidar=lidar, smc=smc)
        self.pipe.scheduler = sched
        try:
            with torch.autocast("cuda"):
                out = self.pipe([prep["prompt"]] * n, [prep["cond"]] * n, num_inference_steps=steps,
                                generator=generators, height=prep["cond"].size[1], width=prep["cond"].size[0],
                                guidance_scale=guidance_scale, negative_prompt=[prep["negative_prompt"]] * n,
                                conditioning_scale=1.0, start_point="lr",
                                ram_encoder_hidden_states=prep["ram"].repeat(n, *([1] * (prep["ram"].dim() - 1))),
                                latent_tiled_size=96, latent_tiled_overlap=4, args=True,
                                output_type="latent" if return_latents else "pil")
        finally:
            self.pipe.scheduler = self.ddpm
        if return_latents:
            lat = out.images
            imgs = self.decode_latents(lat)
            return self._finish(imgs, prep), lat
        return self._finish(out.images, prep), None

    @torch.no_grad()
    def decode_latents(self, lat):
        # SeeSR latents are fp32 (the LR start encodes with latent_dist.sample(), whose exp runs in fp32 under
        # autocast) while the VAE is fp16: decode under autocast, exactly as the pipeline decodes its own output.
        with torch.autocast("cuda", enabled=str(lat.device).startswith("cuda")):
            image = self.pipe.vae.decode(lat / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(image, output_type="pil")


def seed_of(*parts: int) -> int:
    s = 0
    for p in parts:
        s = (s * 1_000_003 + int(p)) % (2 ** 62)
    return s


def pil_to_pm1(images, device) -> torch.Tensor:
    """List of PIL images -> float tensor in [-1, 1], [n, 3, H, W]."""
    arr = np.stack([np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images])
    return torch.tensor(arr, device=device).permute(0, 3, 1, 2) * 2 - 1
