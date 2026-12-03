# Generate images with Stable Diffusion 1.5, with or without your LoRA(s).
#
# Run from this folder, e.g.:
#   python generate_lora.py --prompt "a staircase, zhdkstyle"                                    (no LoRA)
#   python generate_lora.py --prompt "a staircase, zhdkstyle" --lora lora-my-data/step-01500
#   python generate_lora.py --prompt "a staircase, zhdkstyle" --lora lora-my-data/step-01500 --scale 0.5
#
# Several LoRAs at once, each with its own strength (same order):
#   python generate_lora.py --prompt "..." --lora lora-a/step-01500 lora-b/step-01500 --scale 0.7 0.5
#
# --scale is like the "mix" in merge_models.py: 0 = LoRA off, 1 = full strength,
# 1.5 = exaggerated, negative = pushes AWAY from what the LoRA learned.

import argparse
import os
import torch
from diffusers import AutoencoderKL, StableDiffusionPipeline
from diffusers.utils import make_image_grid

parser = argparse.ArgumentParser(description="Generate images with Stable Diffusion 1.5 and LoRAs")
parser.add_argument("--prompt", required=True, help="what to generate")
parser.add_argument("--negative", default="", help="what to avoid, e.g. 'blurry, text'")
parser.add_argument("--lora", nargs="*", default=[], help="one or more LoRA folders (e.g. lora-my-data/step-01500)")
parser.add_argument("--scale", nargs="*", type=float, default=[], help="strength per LoRA, default 1.0")
parser.add_argument("--num", type=int, default=4, help="how many images to generate")
parser.add_argument("--seed", type=int, default=0, help="same seed = same images, new seed = new images")
parser.add_argument("--steps", type=int, default=30, help="denoising steps: 20-50 is usual")
parser.add_argument("--guidance", type=float, default=7.5,
                    help="how strictly to follow the prompt: 1 = loose/dreamy, 7.5 = normal, 15+ = harsh, oversaturated")
parser.add_argument("--width", type=int, default=512, help="image width, divisible by 8")
parser.add_argument("--height", type=int, default=512, help="image height, divisible by 8")
parser.add_argument("--better-vae", action="store_true",
                    help="use stabilityai/sd-vae-ft-mse (the VAE from vae_latent_space) for sharper faces and details")
parser.add_argument("--no-safety-checker", action="store_true",
                    help="switch off the built-in filter that turns flagged images black")
parser.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5", help="base model")
parser.add_argument("--out", default="generated", help="folder to save the images in")
args = parser.parse_args()

# NVIDIA GPU (Spark) -> bfloat16 (fast, less memory). Mac -> full precision (half precision can give black images)
if torch.cuda.is_available():
    device, dtype = "cuda", torch.bfloat16
elif torch.backends.mps.is_available():
    device, dtype = "mps", torch.float32
else:
    device, dtype = "cpu", torch.float32

extra = {}
if args.better_vae:
    extra["vae"] = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
if args.no_safety_checker:
    extra.update(safety_checker=None, requires_safety_checker=False)

pipeline = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, **extra).to(device)
if device == "mps":
    pipeline.enable_attention_slicing()  # uses less memory on Macs, a bit slower

# Load the LoRAs and set how strong each one is
if args.lora:
    scales = args.scale + [1.0] * (len(args.lora) - len(args.scale))  # missing scales = 1.0
    names = []
    for i, folder in enumerate(args.lora):
        name = f"lora{i}"
        pipeline.load_lora_weights(folder, adapter_name=name)
        names.append(name)
    pipeline.set_adapters(names, adapter_weights=scales[:len(names)])
    print("LoRAs: " + ", ".join(f"{f} x {s}" for f, s in zip(args.lora, scales)))

generator = torch.Generator(device="cpu").manual_seed(args.seed)
images = pipeline(
    args.prompt,
    negative_prompt=args.negative or None,
    num_images_per_prompt=args.num,
    num_inference_steps=args.steps,
    guidance_scale=args.guidance,
    width=args.width,
    height=args.height,
    generator=generator,
).images

# File names include seed and LoRA strengths, so nothing gets overwritten
os.makedirs(args.out, exist_ok=True)
lora_part = "_".join(f"{f.strip('/').replace('/', '-')}x{s:g}"
                     for f, s in zip(args.lora, args.scale + [1.0] * len(args.lora))) or "nolora"
name = f"seed{args.seed}_{lora_part}"
for i, image in enumerate(images):
    image.save(f"{args.out}/{name}_{i:02d}.png")
make_image_grid(images, rows=1, cols=len(images)).save(f"{args.out}/{name}_grid.png")
print(f"Saved {len(images)} images to {args.out}/")
