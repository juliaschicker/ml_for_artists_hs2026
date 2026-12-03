# LoRA with Stable Diffusion 1.5

> **How to read this file**
>
> - Grey boxes that start with `>>>` are **commands for the terminal**.
>   Copy only the part **after** `>>>`. **Do not copy the `>>>` itself!** Then press Enter.
> - Grey boxes **without** `>>>` show how a line in a Python file should look.
>   Change that line in your editor, then save the file.

A **LoRA** is a small add-on for a big, already trained model. Stable Diffusion stays frozen; only a few small
extra layers are trained on your images. The result is a file of a few MB that you can switch on, off, make
stronger or weaker, and mix with other LoRAs.

| File | What it does |
|---|---|
| `prepare_dataset.py` | makes your images smaller and writes the captions (`metadata.jsonl`) |
| `lora_config.py` | all training settings |
| `train_lora.py` | trains the LoRA |
| `generate_lora.py` | generates images with or without LoRAs |

> ⚠️ **Where to train:** on the Spark (fast), or on a Mac with **32 GB or more** (slow, around an hour or more).
> Generating images works on every computer, also with 8 GB (slowly).

---

# Part 1: Setup (only once)

**1.** Your terminal has to be in the `stable-diffusion` folder and the venv has to be active (`(venv)` at the beginning of the line).

**2.** Install the two extra libraries:

```bash
>>> pip install transformers peft "huggingface-hub<2"
```

The `"huggingface-hub<2"` part makes sure the installed `diffusers` keeps working.

**3.** The first training or generation downloads Stable Diffusion 1.5 (about 5 GB). This takes a while, but only happens once.

---

# Part 2: Dataset

**1.** Put your images in a folder, e.g. `my-lora-data/dataset`. **20–100 images** are enough for a LoRA.

**2.** Think of a **trigger word**: a made-up word that does not exist yet, e.g. `zhdkstyle`. The LoRA learns to connect this word with your images.

**3.** Prepare the dataset:

```bash
>>> python prepare_dataset.py --input my-lora-data/dataset --output my-lora-data/dataset_512 --caption "a photo, zhdkstyle"
```

This makes all images smaller (shortest side 512 px) and gives every image the caption `a photo, zhdkstyle`.
Broken images are skipped and listed.

**Optional – a caption per image:** put a `.txt` file with the same name next to an image
(`frame-0109.jpg` + `frame-0109.txt`). Its text becomes the caption of that image. Captions are a creative tool:
what you write is what the model will connect with your images – also wrong or poetic captions.

---

# Part 3: Training

**1.** Open `lora_config.py` and check:

```python
dataset_dir = "my-lora-data/dataset_512"
output_dir = "lora-my-data"
validation_prompt = "a staircase, zhdkstyle"
```

- `output_dir`: a **new name** for every LoRA, otherwise you overwrite the old one.
- `validation_prompt`: the prompt for the test images during training. Use your trigger word.

**2.** On the **Spark**, also change these for more speed:

```python
train_batch_size = 4
gradient_accumulation_steps = 1
gradient_checkpointing = False
num_workers = 8
```

**3.** Start the training:

```bash
>>> python train_lora.py
```

**4.** While it trains, look into `lora-my-data/samples/`:
- `step-00000.png` = Stable Diffusion **before** training
- every 250 steps a new image grid with the same prompt and seed, so you can see the LoRA taking over

Every 250 steps a snapshot of the LoRA is saved in its own folder, e.g. `lora-my-data/step-00500/`.

---

# Part 4: Generating images

**1.** Without LoRA (to compare):

```bash
>>> python generate_lora.py --prompt "a staircase, zhdkstyle"
```

**2.** With your LoRA:

```bash
>>> python generate_lora.py --prompt "a staircase, zhdkstyle" --lora lora-my-data/step-01500
```

> ⚠️ The folder after `--lora` must exist. Use the last snapshot or any earlier one.

**3.** Try different strengths with `--scale`:

```bash
>>> python generate_lora.py --prompt "a staircase, zhdkstyle" --lora lora-my-data/step-01500 --scale 0.5
```

`0` = LoRA off, `1` = normal, `1.5` = exaggerated, `-1` = pushes **away** from what the LoRA learned.

**4.** Mix two LoRAs, each with its own strength (same order):

```bash
>>> python generate_lora.py --prompt "a staircase" --lora lora-a/step-01500 lora-b/step-01500 --scale 0.7 0.5
```

**5.** Change the images with `--seed 1`, `--seed 2` … The images are saved in `generated/`; the file names
contain the seed and the LoRA strengths, so nothing gets overwritten.

---

## Settings to play with

| Where | Setting | What happens |
|---|---|---|
| `lora_config.py` | `rank` | 1–4 = subtle flavour, 8–16 = normal, 64+ = learns a lot, copies your images quickly |
| `lora_config.py` | `max_train_steps` | longer = stronger. Compare the snapshots |
| `lora_config.py` | `learning_rate` | `1e-4` normal, `5e-4` burns the style in hard, `1e-3` usually breaks it |
| `generate_lora.py` | `--scale` | strength of the LoRA, also negative or above 1 |
| `generate_lora.py` | `--guidance` | how strictly the prompt is followed: 1 = dreamy, 7.5 = normal, 15+ = harsh |
| `generate_lora.py` | `--steps` | 30 = normal, 5–10 = unfinished, painterly |
| `generate_lora.py` | `--negative` | what to avoid, e.g. `--negative "text, blurry"` |
| `generate_lora.py` | `--width` / `--height` | other formats, e.g. `--width 768 --height 512` (divisible by 8) |
| `generate_lora.py` | `--better-vae` | uses the VAE from `vae_latent_space` instead of the original one |

> ⚠️ **Black images?** Stable Diffusion has a built-in filter that turns images it flags black. It sometimes flags
> harmless images. You can switch it off for your own experiments with `--no-safety-checker` (and in training with
> `safety_checker = False`).
