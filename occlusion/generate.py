import gc
import time

import numpy as np
import torch
from diffusers import AutoencoderKLLTXVideo, LTXConditionPipeline
from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from .config import LTX_FPS

EMBED_KEYS = ("prompt_embeds", "prompt_attention_mask", "negative_prompt_embeds", "negative_prompt_attention_mask")


def encode_prompts(model_id, prompt, negative_prompt, path, max_len=256):
    pipe = LTXConditionPipeline.from_pretrained(
        model_id, transformer=None, vae=None, torch_dtype=torch.bfloat16,
    )
    with torch.no_grad():
        out = pipe.encode_prompt(
            prompt=prompt, negative_prompt=negative_prompt, do_classifier_free_guidance=True,
            max_sequence_length=max_len, device="cpu", dtype=torch.float32,
        )
    emb = dict(zip(EMBED_KEYS, out))
    for k in ("prompt_embeds", "negative_prompt_embeds"):
        if not torch.isfinite(emb[k]).all():
            raise RuntimeError(f"{k} has non-finite values")
        if emb[k].abs().max() > 6e4:
            raise RuntimeError(f"{k} would overflow in fp16")
    torch.save({"prompt": prompt, "negative_prompt": negative_prompt, **emb}, path)
    del pipe
    gc.collect()
    return emb


def load_embeds(path, prompt, negative_prompt, device, dtype):
    d = torch.load(path)
    if d["prompt"] != prompt or d["negative_prompt"] != negative_prompt:
        raise ValueError("cached embeddings were computed for another prompt")
    return {
        k: d[k].to(device, dtype) if "embeds" in k else d[k].to(device)
        for k in EMBED_KEYS
    }


def load_pipeline(model_id, device="cuda:0", dtype=torch.float16, vae_dtype=torch.float32, offload=False):
    vae = AutoencoderKLLTXVideo.from_pretrained(model_id, subfolder="vae", torch_dtype=vae_dtype)
    pipe = LTXConditionPipeline.from_pretrained(
        model_id, vae=vae, text_encoder=None, tokenizer=None, torch_dtype=dtype,
    )
    pipe.vae.enable_tiling()
    if offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def decode_raw(pipe, lat, settings, generator):
    vae = pipe.vae
    lat = lat.to(vae.dtype)
    temb = None
    if vae.config.timestep_conditioning:
        s = settings.decode_noise_scale
        noise = randn_tensor(lat.shape, generator=generator, device=lat.device, dtype=lat.dtype)
        lat = (1 - s) * lat + s * noise
        temb = torch.tensor([settings.decode_timestep], device=lat.device, dtype=lat.dtype)
    video = vae.decode(lat, temb, return_dict=False)[0].float()
    finite = bool(torch.isfinite(video).all())
    video = pipe.video_processor.postprocess_video(video, output_type="np")[0]
    return (np.nan_to_num(video) * 255).round().clip(0, 255).astype(np.uint8), finite


def generate(pipe, cond_frames, embeds, settings, seed, num_frames, width=None, height=None, steps=None):
    width = width or settings.width
    height = height or settings.height
    device = pipe._execution_device
    generator = torch.Generator(device=device).manual_seed(seed)
    bad_steps = []

    def check(p, i, t, kw):
        if not torch.isfinite(kw["latents"]).all():
            bad_steps.append(i)
        return kw

    cond = LTXVideoCondition(video=[Image.fromarray(f) for f in cond_frames], frame_index=0, strength=1.0)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    lat = pipe(
        conditions=[cond], **embeds,
        width=width, height=height, num_frames=num_frames, frame_rate=LTX_FPS,
        num_inference_steps=steps or settings.steps, guidance_scale=settings.guidance,
        image_cond_noise_scale=settings.image_cond_noise_scale,
        generator=generator, output_type="latent", callback_on_step_end=check,
    ).frames
    vae = pipe.vae
    lat = pipe._denormalize_latents(lat, vae.latents_mean, vae.latents_std, vae.config.scaling_factor)
    frames, finite = decode_raw(pipe, lat, settings, generator)
    torch.cuda.synchronize(device)
    del lat
    torch.cuda.empty_cache()
    return frames, {
        "seconds": time.perf_counter() - t0,
        "nan_steps": bad_steps,
        "decoded_finite": finite,
        **frame_stats(frames),
    }


@torch.no_grad()
def vae_roundtrip(pipe, frames, settings, seed=0):
    vae = pipe.vae
    device = pipe._execution_device
    h, w = frames[0].shape[:2]
    x = pipe.video_processor.preprocess_video([Image.fromarray(f) for f in frames], h, w).to(device, vae.dtype)
    lat = vae.encode(x).latent_dist.mode()
    generator = torch.Generator(device=device).manual_seed(seed)
    out, _ = decode_raw(pipe, lat, settings, generator)
    return out


def frame_stats(frames):
    f = np.asarray(frames, dtype=np.float32)
    per = f.reshape(len(f), -1)
    return {
        "mean": float(f.mean()),
        "std": float(f.std()),
        "black_frames": int(((per.mean(1) < 5) | (per.std(1) < 2)).sum()),
    }


def precision_check(pipe, embeds, settings, cond_frames):
    small = [np.asarray(Image.fromarray(f).resize((256, 160))) for f in cond_frames[:9]]
    frames, info = generate(pipe, small, embeds, settings, seed=0, num_frames=17, width=256, height=160, steps=4)
    info["ok"] = not info["nan_steps"] and info["decoded_finite"] and info["black_frames"] == 0
    return frames, info
