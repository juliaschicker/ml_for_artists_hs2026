#!/usr/bin/env python3
"""
Convert HEIC/HEIF and DNG (plus other common RAW) images to JPG.

Usage:
    python3 convert_to_jpg.py INPUT_FOLDER [-o OUTPUT_FOLDER] [-q 92] [--overwrite]

- Searches INPUT_FOLDER and all its subfolders.
- Writes JPGs to OUTPUT_FOLDER (default: INPUT_FOLDER/jpg), mirroring the
  subfolder structure. Originals are never modified or deleted.
- Skips files whose JPG already exists, unless --overwrite is given.
- Keeps EXIF metadata (date, camera, GPS...) and colour profiles.

Requirements (install once):
    pip install pillow pillow-heif rawpy
Optional: if `exiftool` is installed, RAW/DNG metadata is copied too.
"""

import argparse
import multiprocessing as mp
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HEIC_EXT = {".heic", ".heif"}
RAW_EXT = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2"}


def convert_heic(src: Path, dst: Path, quality: int) -> None:
    from PIL import Image, ImageOps
    import pillow_heif

    pillow_heif.register_heif_opener()
    with Image.open(src) as im:
        exif = im.getexif()
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im)  # bake rotation into the pixels
        exif[0x0112] = 1                  # ...and reset the orientation tag
        im.convert("RGB").save(
            dst, "JPEG", quality=quality, optimize=True,
            exif=exif.tobytes(), icc_profile=icc,
        )


def convert_raw(src: Path, dst: Path, quality: int) -> None:
    import rawpy
    from PIL import Image

    with rawpy.imread(str(src)) as raw:
        rgb = raw.postprocess(use_camera_wb=True, output_bps=8)  # also applies rotation
    Image.fromarray(rgb).save(dst, "JPEG", quality=quality, optimize=True)

    # Copy metadata from the RAW file if exiftool is available
    # (Orientation excluded, since the pixels are already rotated).
    if shutil.which("exiftool"):
        subprocess.run(
            ["exiftool", "-q", "-q", "-overwrite_original",
             "-TagsFromFile", str(src), "-all:all", "--Orientation", str(dst)],
            check=False,
        )


def convert_one(src: Path, dst: Path, quality: int) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    try:
        if src.suffix.lower() in HEIC_EXT:
            convert_heic(src, tmp, quality)
        else:
            convert_raw(src, tmp, quality)
        tmp.replace(dst)  # only appears once fully written
        return f"OK    {src}"
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return f"FAIL  {src}  ({e})"


def main() -> None:
    p = argparse.ArgumentParser(description="Convert HEIC and DNG/RAW images to JPG.")
    p.add_argument("input", type=Path, help="folder containing the images")
    p.add_argument("-o", "--output", type=Path, help="output folder (default: INPUT/jpg)")
    p.add_argument("-q", "--quality", type=int, default=92, help="JPG quality 1-100 (default 92)")
    p.add_argument("--overwrite", action="store_true", help="re-convert even if the JPG exists")
    args = p.parse_args()

    src_root = args.input.expanduser().resolve()
    out_root = (args.output or src_root / "jpg").expanduser().resolve()
    if not src_root.is_dir():
        sys.exit(f"Not a folder: {src_root}")

    jobs = []
    for src in sorted(src_root.rglob("*")):
        if not src.is_file() or out_root in src.parents:
            continue
        if src.suffix.lower() not in HEIC_EXT | RAW_EXT:
            continue
        rel = src.relative_to(src_root)
        dst = out_root / rel.parent / (src.stem + ".jpg")
        # avoid clashes like IMG_1.heic + IMG_1.dng in the same folder
        if any(s.stem == src.stem and s != src and s.suffix.lower() in HEIC_EXT | RAW_EXT
               for s in src.parent.iterdir()):
            dst = dst.with_name(f"{src.stem}_{src.suffix[1:].lower()}.jpg")
        if dst.exists() and not args.overwrite:
            continue
        jobs.append((src, dst))

    if not jobs:
        print("Nothing to convert.")
        return

    print(f"Converting {len(jobs)} file(s) to {out_root}")
    failed = 0
    with ProcessPoolExecutor(mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(convert_one, s, d, args.quality) for s, d in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            msg = f.result()
            failed += msg.startswith("FAIL")
            print(f"[{i}/{len(jobs)}] {msg}")

    print(f"Done: {len(jobs) - failed} converted, {failed} failed.")


if __name__ == "__main__":
    main()