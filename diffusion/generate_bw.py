# Generate images with less colourful (or completely grey) noise.
# Made for models trained on black-and-white or desaturated images.
#
# Normally every colour channel (red, green, blue) gets its OWN random noise,
# so the noise looks like colourful confetti. A model that has only seen grey images
# never learned much about colour, so it can struggle to remove that colourful noise.
#
# This script mixes two kinds of noise:
#   grey noise   = the SAME random number for red, green and blue -> grey speckles
#   colour noise = a different random number per channel          -> colourful speckles
# --saturation decides the mix: 0 = only grey noise, 1 = only colour noise (= normal generation)
#
# Diffusion adds a little fresh noise at EVERY denoising step, not only at the start.
# This script controls that noise too, so it stays grey the whole way.
#
# Run from this folder, e.g.:
#   python generate_bw.py --model ddpm-my-data-0-64 --seed 1
#   python generate_bw.py --model ddpm-my-data-0-64 --seed 1 --saturation 0.3
#   python generate_bw.py --model ddpm-my-data-0-64 --seed 1 --grey-output

import argparse
import os
import torch
# DDIMScheduler: a denoising method that lets us hand in our own noise at every step
from diffusers import DDPMPipeline, DDIMScheduler
from diffusers.utils import make_image_grid
from PIL import Image


# Settings you can change from the terminal
parser = argparse.ArgumentParser(description="Generate images with grey / desaturated noise")
parser.add_argument("--num", type=int, default=8, help="how many images to generate")
parser.add_argument("--seed", type=int, default=0, help="same seed = same images, new seed = new images")
parser.add_argument("--steps", type=int, default=250, help="denoising steps: 1000 = slow, 250 = good, 50 = fast")
parser.add_argument("--model", default="ddpm-butterflies-64", help="folder of the trained model")
parser.add_argument("--out", default="generated", help="folder to save the images in")
parser.add_argument("--saturation", type=float, default=0.0,
                    help="colour of the noise: 0 = grey noise, 1 = normal colourful noise, in between = mix")
parser.add_argument("--eta", type=float, default=1.0,
                    help="how much fresh noise is added at each step: 1 = like normal training (grainier), 0 = none (smoother)")
parser.add_argument("--grey-output", action="store_true",
                    help="also turn the finished images fully black-and-white")
args = parser.parse_args()


# Load the trained model (the UNet = the network that predicts the noise)
pipeline = DDPMPipeline.from_pretrained(args.model)
unet = pipeline.unet

# Use the Apple GPU if available, otherwise the CPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
unet.to(device)
unet.eval()

# Swap the model's noise schedule for DDIM, which accepts our own noise at every step.
# With eta = 1 it behaves like the normal (DDPM) generation.
scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
scheduler.set_timesteps(args.steps)

# Random number generator: same seed = same noise = same images
generator = torch.Generator(device="cpu").manual_seed(args.seed)
size = unet.config.sample_size
shape = (args.num, 3, size, size)


def make_noise():
    """Noise with adjustable colourfulness. Each channel always keeps the same strength."""
    grey = torch.randn((args.num, 1, size, size), generator=generator).repeat(1, 3, 1, 1)
    colour = torch.randn(shape, generator=generator)
    s = max(0.0, min(1.0, args.saturation))
    # mix so the overall strength of the noise stays the same as during training
    noise = (1 - s ** 2) ** 0.5 * grey + s * colour
    return noise.to(device)


# Start from (grey) noise
images = make_noise()

# Remove the noise step by step
for t in scheduler.timesteps:
    with torch.no_grad():
        predicted_noise = unet(images, t).sample
    images = scheduler.step(
        predicted_noise, t, images,
        eta=args.eta,
        variance_noise=make_noise(),  # the fresh noise added at this step: also grey
    ).prev_sample

# Convert from the model's range (-1 to 1) to normal pictures (0 to 255)
images = (images / 2 + 0.5).clamp(0, 1)
images = (images.cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype("uint8")
pil_images = [Image.fromarray(image) for image in images]
if args.grey_output:
    pil_images = [image.convert("L").convert("RGB") for image in pil_images]

# Save each image separately; file names include seed and saturation so nothing gets overwritten
os.makedirs(args.out, exist_ok=True)
name = f"bw_seed{args.seed}_sat{args.saturation:g}"
for i, image in enumerate(pil_images):
    image.save(f"{args.out}/{name}_{i:02d}.png")
make_image_grid(pil_images, rows=1, cols=args.num).save(f"{args.out}/{name}_grid.png")
print(f"Saved {args.num} images to {args.out}/")
