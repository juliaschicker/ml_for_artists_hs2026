# Train a LoRA for Stable Diffusion 1.5 on your own images.
# Based on the official diffusers example "train_text_to_image_lora.py", shortened and commented.
#
# Stable Diffusion has three parts:
#   VAE          = turns images into latents and back (you know it from vae_latent_space)
#   text encoder = turns the caption into numbers the UNet can "listen" to
#   UNet         = removes noise from latents step by step, guided by the text (like in the diffusion folder)
# All three stay frozen. We only train small LoRA layers that are added next to the UNet's attention layers.
#
# Settings: lora_config.py
# Run from this folder:   python train_lora.py
# Results in output_dir:  step-XXXX/ (LoRA snapshots), samples/ (test images), logs/

import math
import os

# PyTorch: tensors, neural networks, GPU support
import torch
import torch.nn.functional as F
# torchvision: resizing, cropping, flipping and normalising the images
from torchvision import transforms
# Hugging Face datasets: loads the image folder together with metadata.jsonl (the captions)
from datasets import load_dataset
# transformers: the CLIP text encoder and its tokenizer (splits a caption into word pieces)
from transformers import CLIPTextModel, CLIPTokenizer
# diffusers: the Stable Diffusion parts
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers, make_image_grid
# peft: adds the LoRA layers to the UNet and gets them out again for saving
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
# accelerate: runs on the right device (NVIDIA GPU / Apple GPU / CPU) and handles mixed precision
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm.auto import tqdm

from lora_config import config


# ----- Device and precision -----
if config.mixed_precision == "auto":
    mixed_precision = "bf16" if torch.cuda.is_available() else "no"   # bf16 on NVIDIA, full precision on Mac
else:
    mixed_precision = config.mixed_precision

accelerator = Accelerator(
    mixed_precision=mixed_precision,
    gradient_accumulation_steps=config.gradient_accumulation_steps,
    log_with="tensorboard",
    project_dir=os.path.join(config.output_dir, "logs"),
)
set_seed(config.seed)

# The frozen parts can be stored in a smaller number format to save memory
weight_dtype = torch.float32
if mixed_precision == "bf16":
    weight_dtype = torch.bfloat16
elif mixed_precision == "fp16":
    weight_dtype = torch.float16


# ----- Load the Stable Diffusion parts -----
print(f"Loading {config.pretrained_model} (the first time this downloads ~5 GB)")
tokenizer = CLIPTokenizer.from_pretrained(config.pretrained_model, subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(config.pretrained_model, subfolder="text_encoder")
vae = AutoencoderKL.from_pretrained(config.pretrained_model, subfolder="vae")
unet = UNet2DConditionModel.from_pretrained(config.pretrained_model, subfolder="unet")
noise_scheduler = DDPMScheduler.from_pretrained(config.pretrained_model, subfolder="scheduler")

# Freeze everything: the original model does not change
vae.requires_grad_(False)
text_encoder.requires_grad_(False)
unet.requires_grad_(False)

vae.to(accelerator.device, dtype=weight_dtype)
text_encoder.to(accelerator.device, dtype=weight_dtype)
unet.to(accelerator.device, dtype=weight_dtype)

# Add the LoRA layers next to the attention layers of the UNet (to_q, to_k, to_v, to_out).
# rank = how big the small extra tables are
unet.add_adapter(LoraConfig(
    r=config.rank,
    lora_alpha=config.rank,
    init_lora_weights="gaussian",
    target_modules=["to_k", "to_q", "to_v", "to_out.0"],
))

# Only the LoRA layers learn. They stay in full precision, so small updates don't get lost.
lora_parameters = [p for p in unet.parameters() if p.requires_grad]
for p in lora_parameters:
    p.data = p.data.float()

n_lora = sum(p.numel() for p in lora_parameters)
n_total = sum(p.numel() for p in unet.parameters())
print(f"Training {n_lora:,} LoRA numbers ({100 * n_lora / n_total:.2f}% of the UNet)")

if config.gradient_checkpointing:
    unet.enable_gradient_checkpointing()


# ----- Dataset -----
# imagefolder + metadata.jsonl gives two columns: "image" and "text" (the caption)
dataset = load_dataset("imagefolder", data_dir=config.dataset_dir, split="train")

preprocess = transforms.Compose([
    transforms.Resize(config.resolution, interpolation=transforms.InterpolationMode.BILINEAR),  # shortest side = resolution
    transforms.CenterCrop(config.resolution) if config.center_crop else transforms.RandomCrop(config.resolution),
    transforms.RandomHorizontalFlip() if config.random_flip else transforms.Lambda(lambda x: x),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def tokenize(captions):
    # Caption -> list of numbers (word pieces), always 77 long (filled up or cut off)
    return tokenizer(
        captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
    ).input_ids


def transform(examples):
    examples["pixel_values"] = [preprocess(image.convert("RGB")) for image in examples["image"]]
    examples["input_ids"] = tokenize(examples["text"])
    return examples


def collate(examples):
    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]).float(),
        "input_ids": torch.stack([e["input_ids"] for e in examples]),
    }


dataset.set_transform(transform)
train_dataloader = torch.utils.data.DataLoader(
    dataset, batch_size=config.train_batch_size, shuffle=True, collate_fn=collate, num_workers=config.num_workers
)


# ----- Optimizer and learning rate -----
optimizer = torch.optim.AdamW(lora_parameters, lr=config.learning_rate)
lr_scheduler = get_scheduler(
    config.lr_scheduler,
    optimizer=optimizer,
    num_warmup_steps=config.lr_warmup_steps * accelerator.num_processes,
    num_training_steps=config.max_train_steps * accelerator.num_processes,
)

unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(unet, optimizer, train_dataloader, lr_scheduler)


# ----- Saving and test images -----
def save_lora(step):
    folder = os.path.join(config.output_dir, f"step-{step:05d}")
    lora_layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(accelerator.unwrap_model(unet)))
    StableDiffusionPipeline.save_lora_weights(folder, unet_lora_layers=lora_layers, safe_serialization=True)
    print(f"\nSaved LoRA snapshot to {folder}/")


def generate_samples(step):
    pipeline = StableDiffusionPipeline.from_pretrained(
        config.pretrained_model,
        unet=accelerator.unwrap_model(unet),
        text_encoder=text_encoder,
        vae=vae,
        torch_dtype=weight_dtype,
        **({} if config.safety_checker else {"safety_checker": None, "requires_safety_checker": False}),
    ).to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)
    generator = torch.Generator(device="cpu").manual_seed(config.seed)  # same seed every time -> comparable
    with torch.no_grad(), accelerator.autocast():
        images = [
            pipeline(config.validation_prompt, num_inference_steps=config.validation_inference_steps,
                     generator=generator).images[0]
            for _ in range(config.num_validation_images)
        ]
    sample_dir = os.path.join(config.output_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    make_image_grid(images, rows=1, cols=len(images)).save(f"{sample_dir}/step-{step:05d}.png")
    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----- Training -----
if accelerator.is_main_process:
    os.makedirs(config.output_dir, exist_ok=True)
    accelerator.init_trackers("lora")

steps_per_epoch = math.ceil(len(train_dataloader) / config.gradient_accumulation_steps)
num_epochs = math.ceil(config.max_train_steps / steps_per_epoch)
print(f"{len(dataset)} images, {steps_per_epoch} steps per epoch, {num_epochs} epochs, "
      f"{config.max_train_steps} steps in total, mixed precision: {mixed_precision}")

if accelerator.is_main_process:
    generate_samples(0)   # what the model makes BEFORE training, to compare against

progress_bar = tqdm(range(config.max_train_steps), disable=not accelerator.is_local_main_process)
global_step = 0

for epoch in range(num_epochs):
    unet.train()
    for batch in train_dataloader:
        with accelerator.accumulate(unet):
            # 1. Image -> latent with the VAE (scaled into the range the UNet expects)
            latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            # 2. Add random noise at a random strength (timestep) to each latent
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],),
                                      device=latents.device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # 3. Caption -> numbers with the text encoder
            encoder_hidden_states = text_encoder(batch["input_ids"], return_dict=False)[0]

            # 4. What should the UNet predict? For SD 1.5 this is the noise ("epsilon")
            if noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                target = noise

            # 5. UNet guesses, loss measures how wrong, only the LoRA layers get corrected
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states, return_dict=False)[0]
            loss = F.mse_loss(model_pred.float(), target.float())

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(lora_parameters, 1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        # One full step is done once the accumulated batches were used for an update
        if accelerator.sync_gradients:
            progress_bar.update(1)
            global_step += 1
            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if accelerator.is_main_process:
                last_step = global_step == config.max_train_steps
                if global_step % config.save_steps == 0 or last_step:
                    save_lora(global_step)
                if global_step % config.validation_steps == 0 or last_step:
                    generate_samples(global_step)

        if global_step >= config.max_train_steps:
            break
    if global_step >= config.max_train_steps:
        break

accelerator.end_training()
print("Done.")
