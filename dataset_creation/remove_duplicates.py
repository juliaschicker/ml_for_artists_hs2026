#!/usr/bin/env python3
# Usage: python3 dedupe_images.py /path/to/folder
# Needs Pillow once:  pip3 install pillow
import sys, hashlib, shutil
from pathlib import Path
from PIL import Image

folder = Path(sys.argv[1])
dupes = folder / "_duplicates"
dupes.mkdir(exist_ok=True)
EXT = {".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".heic", ".webp", ".bmp"}

def visual_hash(path):
    # Shrink to 16x16 greyscale; same picture at any size gives the same pattern
    img = Image.open(path).convert("L").resize((16, 16))
    px = list(img.getdata())
    avg = sum(px) / len(px)
    return "".join("1" if p > avg else "0" for p in px)

groups = {}
for f in folder.iterdir():
    if f.suffix.lower() not in EXT:
        continue
    try:
        key = visual_hash(f)
    except Exception:
        key = hashlib.md5(f.read_bytes()).hexdigest()  # fallback: exact match only
    groups.setdefault(key, []).append(f)

moved = 0
for files in groups.values():
    if len(files) < 2:
        continue
    def size(f):
        try:
            w, h = Image.open(f).size
            return (w * h, f.stat().st_size)
        except Exception:
            return (0, f.stat().st_size)
    files.sort(key=size, reverse=True)  # biggest first = the one we keep
    for f in files[1:]:
        shutil.move(str(f), dupes / f.name)
        moved += 1
    print(f"kept {files[0].name}, moved {len(files)-1}")

print(f"\nDone: {moved} duplicates moved to {dupes}")