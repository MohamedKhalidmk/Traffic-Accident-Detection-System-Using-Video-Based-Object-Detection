import os
import cv2
import pandas as pd
import re
from collections import defaultdict

class NAXERVideoBuilder:
    def __init__(self, csv_path, video_dir, output_dir):
        self.csv_path = csv_path
        self.video_dir = video_dir
        self.output_dir = output_dir

    def build(self):
        df = pd.read_csv(self.csv_path)

        # Ensure video name is zero-padded like 00001
        df["id"] = df["id"].astype(str).str.zfill(5)

        video_label_pairs = []

        for _, row in df.iterrows():
            vidname = row["id"]
            target = row["target"]  # 0 or 1

            label = "crash_train" if target == 1 else "normal_train"
            src_path = os.path.join(self.video_dir, f"{vidname}.mp4")
            out_folder = os.path.join(self.output_dir, label)
            out_path = os.path.join(out_folder, f"{vidname}.mp4")

            if not os.path.exists(src_path):
                print(f"❌ Missing: {src_path}")
                continue

            # Option 1: just copy the video
            with open(src_path, "rb") as src_file, open(out_path, "wb") as dst_file:
                dst_file.write(src_file.read())

            print(f"✅ Copied: {out_path}")
            video_label_pairs.append((str(out_path), target))

        return video_label_pairs
    
class CCDVideoBuilder:
    def __init__(self, csv_path, image_dir, output_dir, fps=20, image_ext='jpg'):
        self.csv_path = csv_path
        self.image_dir = image_dir
        self.output_dir = output_dir
        self.fps = fps
        self.image_ext = image_ext

    def build(self):
        df = pd.read_csv(self.csv_path)
        video_label_pairs = []

        # Build a dict: vidname -> "crash" or "normal"
        label_dict = {}
        for vidname, group in df.groupby("vidname"):
            has_crash = (group["egoinvolve"].str.lower() == "yes").any()
            label_dict[str(vidname).zfill(6)] = "crash" if has_crash else "normal"

        # Group images by video ID
        grouped_frames = defaultdict(list)
        for fname in os.listdir(self.image_dir):
            if not fname.endswith(f".{self.image_ext}"):
                continue

            match = re.match(r"C_(\d{6})_(\d+)\.jpg", fname)
            if not match:
                continue

            vid = match.group(1)
            frame_num = int(match.group(2))
            grouped_frames[vid].append((frame_num, fname))

        for vid, frames in grouped_frames.items():
            if vid not in label_dict:
                continue

            label = label_dict[vid]
            out_folder = os.path.join(self.output_dir, label)
            out_path = os.path.join(out_folder, f"{vid}.mp4")

            # Sort by frame number
            frames = sorted(frames, key=lambda x: x[0])
            frame_imgs = [cv2.imread(os.path.join(self.image_dir, f[1])) for f in frames]
            frame_imgs = [f for f in frame_imgs if f is not None]

            if not frame_imgs:
                continue

            h, w, _ = frame_imgs[0].shape
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (w, h))
            for img in frame_imgs:
                out.write(img)
            out.release()

            print(f"✅ Saved: {out_path}")
            video_label_pairs.append((out_path, 1 if label == "crash" else 0))

        return video_label_pairs
