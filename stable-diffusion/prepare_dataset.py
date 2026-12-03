# Prepare a folder of images for LoRA training.
#
# What it does:
#   1. Opens every image in --input, skips broken ones (and tells you which).
#   2. Makes it smaller (shortest side = --size) and saves it as JPG in --output.
#   3. Writes metadata.jsonl: one line per image with its caption (the text the model learns to connect with it).
#
# Captions:
#   - If there is a .txt file with the same name next to an image (frame-001.jpg + frame-001.txt),
#     its text is used as the caption for that image.
#   - Otherwise every image gets the --caption text.
#   A made-up "trigger word" (e.g. zhdkstyle) in the captions lets you call your style later in prompts.
#
# Run from this folder, e.g.:
#   python prepare_dataset.py --input my-lora-data/dataset --output my-lora-data/dataset_512 --caption "a photo, zhdkstyle"

import argparse
import json
import os
from PIL import Image

parser = argparse.ArgumentParser(description="Resize images and write captions for LoRA training")
parser.add_argument("--input", required=True, help="folder with your original images")
parser.add_argument("--output", required=True, help="folder for the prepared images (is created)")
parser.add_argument("--size", type=int, default=512, help="shortest side of the prepared images")
parser.add_argument("--caption", default="zhdkstyle", help="caption for images without their own .txt file")
args = parser.parse_args()

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")

os.makedirs(args.output, exist_ok=True)
lines = []
broken = []

for file_name in sorted(os.listdir(args.input)):
    if not file_name.lower().endswith(IMAGE_TYPES):
        continue
    path = os.path.join(args.input, file_name)

    # Open the image; broken or incomplete files are skipped instead of crashing the training later
    try:
        with Image.open(path) as image:
            image.load()
            image = image.convert("RGB")
    except Exception as error:
        broken.append(f"{file_name}: {error}")
        continue

    # Shortest side becomes --size, proportions stay the same (the training cuts the square later)
    scale = args.size / min(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)

    base_name = os.path.splitext(file_name)[0]
    new_name = base_name + ".jpg"
    image.save(os.path.join(args.output, new_name), quality=95)

    # Caption: own .txt file if there is one, otherwise the general caption
    caption_file = os.path.join(args.input, base_name + ".txt")
    if os.path.exists(caption_file):
        caption = open(caption_file, encoding="utf-8").read().strip()
    else:
        caption = args.caption
    lines.append({"file_name": new_name, "text": caption})

with open(os.path.join(args.output, "metadata.jsonl"), "w", encoding="utf-8") as f:
    for line in lines:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

print(f"Prepared {len(lines)} images in {args.output}/")
if broken:
    print(f"Skipped {len(broken)} broken image(s):")
    for message in broken:
        print("  " + message)
