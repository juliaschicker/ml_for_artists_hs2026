<!-- Open this file on github: https://github.com/juliaschicker/ml_for_artists_hs2026/blob/main/dataset_creation/how_to.md -->
# Creating datasets

> **How to read this file**
>
> - Grey boxes that start with `>>>` are **commands for the terminal**.
>   Copy only the part **after** `>>>`. **Do not copy the `>>>` itself!** Then press Enter.
> - Grey boxes **without** `>>>` show how a line in a Python file should look.
>   Change that line in Sublime, then save the file.

This folder has two scripts:

- `prepare_faces.py` finds faces in your images and videos and cuts out a square around each face.
- `pick_images.py` picks random images from many folders, makes them smaller, and copies them into one training folder.

Neither script changes your original images. They only read them and save new copies.

---

# Part 1: Face dataset (`prepare_faces.py`)

## Preparation

**1.** The script expects a folder called **`input`** inside the `dataset_creation` folder. Put your images and videos of faces in there. Subfolders are fine.

It can read:

- images: `.jpg`, `.png`, `.tif`, `.webp`, … and iPhone photos (`.heic`)
- videos: `.mp4`, `.mov`, `.avi`, … (it uses every 10th frame)

> ⚠️ For iPhone photos (`.heic`), you need one extra library. Run this once:
>
> ```bash
> >>> pip install pillow-heif
> ```
>
> Without it, the script skips `.heic` files and tells you so.

**2.** If you already have a `faces` folder from an earlier run, rename it or move it somewhere else. Otherwise, the new face crops are mixed with the old ones.

**3.** The first time you run the script, it downloads a small face detection model (~230 KB). You need an internet connection for that.

## Running it

**4.** In your terminal, go to the `dataset_creation` folder. The venv has to be active: there should be `(venv)` at the beginning of the line. Then run:

```bash
>>> python prepare_faces.py
```

**5.** At the end, it tells you how many images and video frames it checked and how many face crops it saved. You find them in the **`faces`** folder.

## ⚠️ Check the results!

**6.** Open the `faces` folder and go through the images. The face detection is good, but not perfect. Delete everything you don't want in your training data, for example:

- **Things that aren't faces:** patterns, shadows, or textures the detector mistook for a face
- **Faces in the background:** posters, paintings, screens, people walking by
- **Blurry or very soft crops:** small faces that had to be enlarged (the script warns you if there are any)
- **Cut-off or tilted faces:** e.g. faces partly hidden by a hand or turned far to the side
- **Too many almost identical images:** videos produce many very similar frames
- **People who didn't agree to be in your dataset**

A clean dataset of 500 good faces works better than 1'000 faces with lots of mistakes in it.

## Settings you can change

All settings are at the top of `prepare_faces.py`:

```python
INPUT_DIR = "input"          # folder with your images and videos
OUTPUT_DIR = "faces"         # folder the face crops are saved to
FRAME_STEP = 10              # videos: use every 10th frame
OUTPUT_SIZE = 256            # final size of every crop in pixels
CROP_SCALE = 2.0             # 1.2 = tight face, 2.0 = whole head, 3.0 = head + shoulders
MIN_CONFIDENCE = 0.8         # higher = fewer false faces, but also misses more real ones
MIN_FACE_SIZE = 40           # ignore faces smaller than this (they get blurry when enlarged)
```

- **Too many similar frames from videos?** Raise `FRAME_STEP`, e.g. to 25 (one frame per second).
- **Too many false faces?** Raise `MIN_CONFIDENCE`, e.g. to 0.9.
- **Too many blurry crops?** Raise `MIN_FACE_SIZE`, e.g. to 80.
- **Fine-tuning the GAN trained on MetFaces?** Set `CROP_SCALE` to about 1.5–1.8, so your faces are framed like the MetFaces portraits.

---

# Part 2: Picking random images (`pick_images.py`)

Useful when you have lots of images spread over many folders (e.g. frames from several videos) and want a random selection of a certain size for training.

## Preparation

**1.** The script picks images from **all subfolders of the folder it is in**. So **copy** `pick_images.py` into the folder whose subfolders contain your images, e.g.:

```
my-footage/
├── pick_images.py
├── video-1/
├── video-2/
└── video-3/
```

> ⚠️ Don't run it inside the `dataset_creation` folder itself. It would pick images from `input`, `faces` and every other subfolder in there.

**2.** Open `pick_images.py` and check the settings at the top:

```python
COUNT = 750                    # how many images to pick
SIZE = (256, 144)              # (width, height) of the copies in pixels
FIT = "crop"                   # "crop" = cut to the right shape from the centre, "stretch" = squeeze (distorts)
OUTPUT_DIR = "training-data"
SEED = 0                       # change it for a different random selection
```

## Running it

**3.** In your terminal, go to the folder where you copied the script. Then run:

```bash
>>> python pick_images.py
```

**4.** The copies are saved in **`training-data`**, next to the script. Their names show which subfolder they came from, e.g. `video-2_frame-0123.jpg`.

> ⚠️ If `training-data` already exists and isn't empty, the script stops. Rename or delete the old folder first, or change `OUTPUT_DIR`.

**5.** Go through the `training-data` folder and delete images you don't want, just like with the faces.
