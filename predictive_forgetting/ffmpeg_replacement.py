#!/usr/bin/env python3
"""
Split a video into frames, or join frames back into a video.
Needs: pip3 install opencv-python

  python3 fmmpeg_replacement.py split  input.mp4  frames_folder
  python3 fmmpeg_replacement.py join   frames_folder  output.mp4  [fps]

Note: audio is not kept. If you split first, join reuses the
original fps automatically (saved in frames_folder/fps.txt).
"""
import sys
import os
import glob
import cv2


def split(video_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    with open(os.path.join(out_dir, "fps.txt"), "w") as f:
        f.write(str(fps))

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # PNG = lossless; change to .jpg for smaller files
        cv2.imwrite(os.path.join(out_dir, f"frame_{i:06d}.png"), frame)
        i += 1
    cap.release()
    print(f"Wrote {i} frames to {out_dir} (fps: {fps})")


def join(frames_dir, out_path, fps=None):
    files = sorted(
        glob.glob(os.path.join(frames_dir, "*.png"))
        + glob.glob(os.path.join(frames_dir, "*.jpg"))
    )
    if not files:
        sys.exit(f"No .png or .jpg images found in {frames_dir}")

    if fps is None:
        fps_file = os.path.join(frames_dir, "fps.txt")
        fps = float(open(fps_file).read()) if os.path.exists(fps_file) else 25

    first = cv2.imread(files[0])
    h, w = first.shape[:2]

    # 'mp4v' works almost everywhere for .mp4.
    # For lossless-ish output use a .avi filename and 'MJPG' instead.
    codec = "MJPG" if out_path.lower().endswith(".avi") else "mp4v"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))

    for f in files:
        img = cv2.imread(f)
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        writer.write(img)
    writer.release()
    print(f"Wrote {len(files)} frames to {out_path} at {fps} fps")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("split", "join"):
        sys.exit(__doc__)
    if sys.argv[1] == "split":
        split(sys.argv[2], sys.argv[3])
    else:
        join(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else None)