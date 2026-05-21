import cv2
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm


def augment_frame(frame: np.ndarray, seed: int = None) -> np.ndarray:
    """
    Apply campus-realistic augmentations to a single frame.
    Covers: brightness, contrast, blur, noise, horizontal flip.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Random brightness / contrast (simulates lighting changes)
    alpha = random.uniform(0.6, 1.4)   # contrast
    beta  = random.randint(-40, 40)    # brightness
    frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)

    # Random Gaussian blur (simulates camera shake / focus issues)
    if random.random() < 0.4:
        ksize = random.choice([3, 5])
        frame = cv2.GaussianBlur(frame, (ksize, ksize), 0)

    # Random Gaussian noise (sensor noise in low light)
    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(5, 20), frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Horizontal flip (mirrors camera perspective)
    if random.random() < 0.5:
        frame = cv2.flip(frame, 1)

    return frame


def augment_yolo_label(label_path: str, flip: bool) -> str:
    """
    If a horizontal flip was applied, mirror the YOLO label x-coords.
    YOLO format: class cx cy w h (all normalized 0–1)
    """
    lines = Path(label_path).read_text().strip().splitlines()
    new_lines = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            new_lines.append(line)
            continue
        cls, cx, cy, w, h = parts
        if flip:
            cx = str(round(1.0 - float(cx), 6))
        new_lines.append(f"{cls} {cx} {cy} {w} {h}")
    return "\n".join(new_lines)


def augment_dataset(images_dir: str, labels_dir: str,
                    output_images: str, output_labels: str,
                    n_augments: int = 3):
    """
    Generate N augmented copies of each image+label pair.
    Use to expand your annotated campus dataset before fine-tuning.

    Args:
        images_dir:    Path to original annotated images
        labels_dir:    Path to corresponding YOLO .txt labels
        output_images: Where to save augmented images
        output_labels: Where to save mirrored labels
        n_augments:    How many augmented variants per image
    """
    Path(output_images).mkdir(parents=True, exist_ok=True)
    Path(output_labels).mkdir(parents=True, exist_ok=True)

    images = list(Path(images_dir).glob("*.jpg")) + \
             list(Path(images_dir).glob("*.png"))

    print(f"Augmenting {len(images)} images × {n_augments} variants each...")
    total = 0

    for img_path in tqdm(images):
        label_path = Path(labels_dir) / (img_path.stem + ".txt")
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        for i in range(n_augments):
            seed = hash(str(img_path) + str(i)) % (2**31)
            random.seed(seed)
            flip = random.random() < 0.5

            aug_frame = augment_frame(frame.copy(), seed=seed)
            out_name  = f"{img_path.stem}_aug{i}"

            cv2.imwrite(str(Path(output_images) / f"{out_name}.jpg"), aug_frame)

            if label_path.exists():
                aug_label = augment_yolo_label(str(label_path), flip)
                (Path(output_labels) / f"{out_name}.txt").write_text(aug_label)

            total += 1

    print(f"Done. Generated {total} augmented samples.")
    return total


if __name__ == "__main__":
    # Smoke test
    import numpy as np
    dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = augment_frame(dummy)
    assert result.shape == dummy.shape
    print("Augment smoke test passed.")