import cv2
import os
import shutil
from pathlib import Path
from tqdm import tqdm
import yaml

def extract_frames(video_path: str, output_dir: str, sample_rate: int = 5):
    """
    Extract every Nth frame from a video file.
    sample_rate=5 means 1 frame every 5 frames.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)

    print(f"Video: {video_path}")
    print(f"Total frames: {total} | FPS: {fps:.1f} | Extracting every {sample_rate} frames")

    saved, idx = 0, 0
    pbar = tqdm(total=total)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_rate == 0:
            fname = Path(output_dir) / f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(fname), frame)
            saved += 1
        idx += 1
        pbar.update(1)

    cap.release()
    pbar.close()
    print(f"Saved {saved} frames to {output_dir}")
    return saved


def extract_all_cameras(videos_dir: str, output_dir: str, sample_rate: int = 5):
    """
    Process all .mp4/.avi files in videos_dir, one subfolder per camera.
    """
    videos = list(Path(videos_dir).glob("**/*.mp4")) + \
             list(Path(videos_dir).glob("**/*.avi"))

    if not videos:
        print(f"No video files found in {videos_dir}")
        return

    total_frames = 0
    for video in videos:
        cam_name = video.stem
        out = str(Path(output_dir) / cam_name)
        n = extract_frames(str(video), out, sample_rate)
        total_frames += n

    print(f"\nDone. Total frames extracted: {total_frames}")


def split_dataset(frames_dir: str, output_dir: str,
                  train=0.7, val=0.15, test=0.15):
    """
    Split annotated frames into train/val/test sets.
    Expects frames_dir to contain images/ and labels/ subfolders (YOLO format).
    """
    import random
    assert abs(train + val + test - 1.0) < 1e-6, "Splits must sum to 1"

    images = sorted((Path(frames_dir) / "images").glob("*.jpg"))
    random.seed(42)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train)
    n_val   = int(n * val)

    splits = {
        "train": images[:n_train],
        "val":   images[n_train:n_train + n_val],
        "test":  images[n_train + n_val:]
    }

    for split, imgs in splits.items():
        (Path(output_dir) / split / "images").mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy(img, Path(output_dir) / split / "images" / img.name)
            label = Path(frames_dir) / "labels" / (img.stem + ".txt")
            if label.exists():
                shutil.copy(label, Path(output_dir) / split / "labels" / label.name)

    print(f"Split complete: {len(splits['train'])} train | "
          f"{len(splits['val'])} val | {len(splits['test'])} test")


def generate_yaml(dataset_dir: str, output_path: str = "data/campus.yaml"):
    """
    Generate the YAML config file needed for YOLOv8 fine-tuning.
    """
    dataset_dir = str(Path(dataset_dir).resolve())
    config = {
        "path": dataset_dir,
        "train": "train/images",
        "val":   "val/images",
        "test":  "test/images",
        "nc": 4,
        "names": ["pedestrian", "vehicle", "motorcycle", "intruder"]
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Dataset YAML saved to {output_path}")
    return output_path


if __name__ == "__main__":
    # Example usage — point at your raw footage folder
    extract_all_cameras(
        videos_dir="data/raw",
        output_dir="data/processed",
        sample_rate=5
    )