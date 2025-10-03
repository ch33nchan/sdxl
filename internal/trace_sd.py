#!/usr/bin/env python3
import argparse, os, json, time, sys, platform
from pathlib import Path
from PIL import Image

# Reduce thread contention
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler, EulerDiscreteScheduler, DPMSolverMultistepScheduler

def pick_device(arg_dev: str) -> torch.device:
    if arg_dev == "cpu":
        return torch.device("cpu")
    if arg_dev == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if arg_dev == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def _vae_dtype(vae: torch.nn.Module):
    try:
        return next(vae.parameters()).dtype
    except StopIteration:
        return torch.float32

def decode_latents_to_pil(vae, latents):
    vae_dev = next(vae.parameters()).device
    vae_dt = _vae_dtype(vae)
    with torch.inference_mode():
        latents = (1 / 0.18215) * latents
        latents = latents.to(device=vae_dev, dtype=vae_dt)
        imgs = vae.decode(latents).sample
        imgs = (imgs / 2 + 0.5).clamp(0, 1)
        imgs_cpu = imgs.detach().to("cpu")
        npy = imgs_cpu.permute(0, 2, 3, 1).numpy()
        npy_u8 = (npy * 255).round().astype("uint8")
        pil = [Image.fromarray(x) for x in npy_u8]
        stats = []
        for arr in npy:
            stats.append({
                "mean": float(arr.mean()),
                "min": float(arr.min()),
                "max": float(arr.max()),
            })
        return pil, stats

def tokenize(tokenizer, text: str):
    tokens = tokenizer(text, padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
    token_ids = tokens.input_ids[0].tolist()
    toks = [tokenizer.convert_ids_to_tokens(tid) for tid in token_ids]
    if tokenizer.pad_token_id in token_ids:
        end = token_ids.index(tokenizer.pad_token_id)
        token_ids = token_ids[:end]
        toks = toks[:end]
    return toks, token_ids

def build_scheduler(pipe, sampler: str):
    cfg = pipe.scheduler.config
    if sampler == "ddim":
        return DDIMScheduler.from_config(cfg)
    if sampler == "euler":
        # Good “big changes early” behavior
        return EulerDiscreteScheduler.from_config(cfg)
    if sampler == "dpmsolver":
        # Smooth/stable; fewer steps needed, but still fine for long traces
        return DPMSolverMultistepScheduler.from_config(cfg)
    # fallback
    return DDIMScheduler.from_config(cfg)

def main():
    print(f"[env] exe={sys.executable} py={sys.version.split()[0]} torch={torch.__version__} mps={torch.backends.mps.is_available()} on {platform.platform()}", flush=True)

    parser = argparse.ArgumentParser(description="Trace SD internals step-by-step.")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--neg", "--negative-prompt", dest="negative_prompt", type=str, default="")
    parser.add_argument("--model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--outdir", type=str, default="out/run1")
    parser.add_argument("--sampler", type=str, choices=["ddim", "euler", "dpmsolver"], default="euler")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=0, help="torch.set_num_threads, 0=leave default")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    outdir = Path(args.outdir)
    (outdir / "images").mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    use_fp16 = device.type in ("mps", "cuda")

    # Load pipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
        safety_checker=None,
        feature_extractor=None,
    )
    # Scheduler selection
    pipe.scheduler = build_scheduler(pipe, args.sampler)

    # Devices: UNet on accel; TE on CPU; VAE on CPU for safe decodes
    if device.type in ("mps", "cuda"):
        pipe.unet.to(device, dtype=torch.float16)
        pipe.text_encoder.to("cpu", dtype=torch.float32)
        pipe.vae.to("cpu", dtype=torch.float32)
    else:
        pipe.to(device)
    pipe.enable_attention_slicing()

    tokenizer = pipe.tokenizer
    unet = pipe.unet
    vae = pipe.vae
    scheduler = pipe.scheduler

    # Token view
    toks, token_ids = tokenize(tokenizer, args.prompt)
    neg_toks, neg_token_ids = tokenize(tokenizer, args.negative_prompt or "")

    # Encode prompt via pipeline helper (handles masks/truncation)
    with torch.inference_mode():
        # encode_prompt returns (embeds, neg_embeds) for recent diffusers;
        # but it still returns a concatenated tensor when using _encode_prompt (deprecated).
        # We call encode_prompt and concatenate manually for CFG.
        try:
            prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
                prompt=args.prompt,
                device=unet.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt=(args.negative_prompt or ""),
            )
            text_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
        except Exception:
            # Fallback to deprecated helper on older versions
            text_embeds = pipe._encode_prompt(
                prompt=args.prompt,
                device=unet.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt=(args.negative_prompt or ""),
            )

    # Latents
    latent_h, latent_w = args.height // 8, args.width // 8
    latents = torch.randn((1, unet.in_channels, latent_h, latent_w), generator=gen, dtype=unet.dtype).to(unet.device)
    if hasattr(scheduler, "init_noise_sigma"):
        latents = latents * scheduler.init_noise_sigma

    scheduler.set_timesteps(args.steps, device=unet.device)
    timesteps = scheduler.timesteps

    trace = {
        "model": args.model,
        "sampler": args.sampler,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "seed": args.seed,
        "steps": args.steps,
        "cfg": args.cfg,
        "width": args.width,
        "height": args.height,
        "device": str(unet.device),
        "timesteps": [int(t.item()) for t in timesteps],
        "tokenization": {"tokens": toks, "ids": token_ids, "neg_tokens": neg_toks, "neg_ids": neg_token_ids},
        "per_step": []
    }

    t0 = time.time()
    for i, t in enumerate(timesteps):
        with torch.inference_mode():
            x_in = scheduler.scale_model_input(latents, t).repeat(2, 1, 1, 1)
            noise_pred = unet(x_in, t, encoder_hidden_states=text_embeds).sample
            noise_uncond, noise_text = noise_pred.chunk(2)

            eps_guided = noise_uncond + args.cfg * (noise_text - noise_uncond)
            step_out = scheduler.step(eps_guided, t, latents, return_dict=True)
            latents = step_out.prev_sample

            # Metrics
            nu = float(noise_uncond.float().pow(2).mean().sqrt().item())
            nt = float(noise_text.float().pow(2).mean().sqrt().item())
            ng = float(eps_guided.float().pow(2).mean().sqrt().item())
            du_t = float(torch.mean((noise_text - noise_uncond).float().abs()).item())
            lat_norm = float(latents.float().pow(2).mean().sqrt().item())

            # Decode (CPU VAE)
            img, img_stats = decode_latents_to_pil(vae, latents)
            p = outdir / "images" / f"step_{i:02d}.png"
            img[0].save(p)

            rec = {
                "index": i,
                "timestep": int(t.item()),
                "noise_uncond_norm": nu,
                "noise_text_norm": nt,
                "noise_guided_norm": ng,
                "delta_ut_l1": du_t,
                "latents_norm": lat_norm,
                "image": str(p.relative_to(outdir)),
                "image_mean": img_stats[0]["mean"],
                "image_min": img_stats[0]["min"],
                "image_max": img_stats[0]["max"],
            }
            if hasattr(step_out, "pred_original_sample") and step_out.pred_original_sample is not None:
                x0_img, _ = decode_latents_to_pil(vae, step_out.pred_original_sample.to(_vae_dtype(vae)))
                x0p = outdir / "images" / f"x0_{i:02d}.png"
                x0_img[0].save(x0p)
                rec["x0_image"] = str(x0p.relative_to(outdir))
            trace["per_step"].append(rec)

    final_img, _ = decode_latents_to_pil(vae, latents)
    final_img[0].save(outdir / "final.png")
    trace["final_image"] = "final.png"
    trace["elapsed_sec"] = round(time.time() - t0, 2)

    with open(outdir / "trace.json", "w") as f:
        json.dump(trace, f, indent=2)

    print(f"Wrote {outdir}/trace.json with {len(trace['per_step'])} steps.")
    print(f"Final image: {outdir/'final.png'}")

if __name__ == "__main__":
    main()