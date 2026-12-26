"""Difix (nvidia/difix_ref) loaded from the local weights. Images are uint8 RGB arrays of any size up to about 704 x 1088."""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
DIFIX = ROOT / "data/robot_height_views/weights"


class Difix:
    def __init__(self):
        sys.path[:0] = [str(DIFIX / "code"), str(DIFIX / "difix_ref/unet"), str(DIFIX / "difix_ref/vae")]
        import transformers
        from autoencoder_kl import AutoencoderKL
        from diffusers import DDPMScheduler
        from pipeline_difix import DifixPipeline
        from unet_2d_condition import UNet2DConditionModel

        p = str(DIFIX / "difix_ref")
        kw = dict(low_cpu_mem_usage=False)
        self.pipe = DifixPipeline(
            vae=AutoencoderKL.from_pretrained(p, subfolder="vae", **kw), unet=UNet2DConditionModel.from_pretrained(p, subfolder="unet", **kw),
            text_encoder=transformers.CLIPTextModel.from_pretrained(p, subfolder="text_encoder"),
            tokenizer=transformers.CLIPTokenizer.from_pretrained(p, subfolder="tokenizer"),
            scheduler=DDPMScheduler.from_pretrained(p, subfolder="scheduler"),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def __call__(self, image, ref):
        h, w = image.shape[:2]
        H, W = -(-h // 64) * 64, -(-w // 64) * 64
        pad = lambda x: Image.fromarray(np.pad(x[:H, :W], ((0, max(0, H - x.shape[0])), (0, max(0, W - x.shape[1])), (0, 0)), "edge"))  # noqa: E731
        out = self.pipe("remove degradation", image=pad(image), ref_image=pad(ref), height=H, width=W, num_inference_steps=1, timesteps=[199],
                        guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(0)).images[0]
        out = np.asarray(out)
        assert out.shape[:2] == (H, W), out.shape
        return out[:h, :w]


def nearest_ref(c2w, cands):
    """Training photo that looks most nearly the same way from nearby: 30 degrees of turning costs as much as 1 m of distance."""
    c2w, C = np.asarray(c2w), np.array([c for _, c in cands])
    ang = np.degrees(np.arccos(np.clip(C[:, :3, 2] @ c2w[:3, 2], -1, 1)))
    return int((ang / 30 + np.linalg.norm(C[:, :3, 3] - c2w[:3, 3], axis=1)).argmin())
