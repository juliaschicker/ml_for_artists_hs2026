# Settings for training a LoRA on Stable Diffusion 1.5 (used by train_lora.py)
#
# A LoRA is a small "add-on" for a big, already trained model. The big model stays frozen;
# only a few small extra tables of numbers are trained next to it. The result is a file
# of a few MB that you can switch on and off (and mix) when generating images.

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # ----- Model and data -----
    pretrained_model = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # downloads ~5 GB the first time
    dataset_dir = "my-lora-data/dataset_512"   # made by prepare_dataset.py (images + metadata.jsonl)
    output_dir = "lora-my-data"                # the folder where snapshots, samples and logs are saved

    # ----- Images -----
    resolution = 512        # Stable Diffusion 1.5 was trained at 512; much lower gets clearly worse
    center_crop = True      # True = cut a square from the middle, False = cut a random square each time
    random_flip = True      # randomly mirror images left/right

    # ----- Training length and speed -----
    train_batch_size = 1             # images per step. Mac: 1. Spark: 4-8 is fine
    gradient_accumulation_steps = 4  # collect 4 batches before updating = like batch size 4 with less memory
    max_train_steps = 1500           # total weight updates. 20 images: ~1000, 100 images: ~2000
    learning_rate = 1e-4             # higher = learns faster and "burns in" more; 1e-3 usually breaks it
    lr_scheduler = "constant"        # "constant" or "cosine" (slowly lowers the learning rate)
    lr_warmup_steps = 0

    # ----- The LoRA itself -----
    rank = 8                # size of the LoRA: 1-4 = subtle flavour, 8-16 = normal, 64+ = learns a lot, overfits fast

    # ----- Computer settings -----
    mixed_precision = "auto"        # "auto" = "bf16" on NVIDIA (Spark), "no" on Mac. Or set "no" / "bf16" / "fp16"
    gradient_checkpointing = True   # saves a lot of memory, costs some speed. Spark: can be False
    num_workers = 2                 # how many processes load images in parallel. Spark: 8

    # ----- Snapshots and test images -----
    save_steps = 250                       # save a snapshot of the LoRA every ... steps
    validation_steps = 250                 # generate test images every ... steps
    validation_prompt = "a staircase, zhdkstyle"   # use your trigger word / caption style here
    num_validation_images = 4
    validation_inference_steps = 30
    safety_checker = True                  # Stable Diffusion's built-in filter; flagged images come out black

    seed = 0  # same seed = same starting LoRA, same data order, same test images


config = TrainingConfig()
