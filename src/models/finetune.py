import yaml
import shutil
from pathlib import Path
from ultralytics import YOLO
import torch


def finetune(
    data_yaml: str,
    pretrained_weights: str = "models/pretrained/yolov8n.pt",
    output_dir: str = "models/finetuned",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    lr0: float = 0.01,
    freeze: int = 10,       # freeze first N backbone layers
    patience: int = 10,     # early stopping patience
    project: str = "results/train",
    name: str = "biu_yolov8",
    device: str = None,
):
    """
    Fine-tune YOLOv8 on the campus dataset using transfer learning.

    Args:
        data_yaml:          Path to campus.yaml (train/val/test splits + class names)
        pretrained_weights: Starting weights (COCO pretrained)
        output_dir:         Where to copy the best weights after training
        epochs:             Max training epochs
        imgsz:              Input image size
        batch:              Batch size (reduce if OOM)
        lr0:                Initial learning rate
        freeze:             Number of backbone layers to freeze (transfer learning)
        patience:           Early stopping — stops if no improvement for N epochs
        project:            YOLO training output root
        name:               Run name (subfolder inside project)
        device:             'cpu', '0' (GPU), or None (auto-detect)
    """
    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"Weights: {pretrained_weights}")
    print(f"Data:    {data_yaml}")
    print(f"Epochs:  {epochs} | Batch: {batch} | Freeze: {freeze} layers\n")

    model = YOLO(pretrained_weights)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        freeze=freeze,
        patience=patience,
        project=project,
        name=name,
        device=device,
        verbose=True,
        plots=True,          # saves training curves to results/train/
        save=True,
        exist_ok=True,
        augment=True,        # built-in mosaic + HSV augmentation
        degrees=5.0,         # rotation augment (useful for camera tilt)
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    # Copy best weights to models/finetuned/
    best = Path(project) / name / "weights" / "best.pt"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    dest = Path(output_dir) / f"{name}_best.pt"
    if best.exists():
        shutil.copy(best, dest)
        print(f"\nBest weights saved to: {dest}")
    else:
        print("Warning: best.pt not found — training may not have completed.")

    return results


def evaluate_finetuned(
    data_yaml: str,
    weights: str,
    imgsz: int = 640,
    split: str = "test",
):
    """
    Run YOLOv8 validation on the test split and print metrics.
    """
    model = YOLO(weights)
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        split=split,
        verbose=True,
    )
    print("\n===== Fine-tuned Model Evaluation =====")
    print(f"  mAP50:      {metrics.box.map50:.4f}")
    print(f"  mAP50-95:   {metrics.box.map:.4f}")
    print(f"  Precision:  {metrics.box.mp:.4f}")
    print(f"  Recall:     {metrics.box.mr:.4f}")
    print("=======================================\n")
    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on campus dataset")
    parser.add_argument("--data",    default="data/campus.yaml", help="Dataset YAML")
    parser.add_argument("--weights", default="models/pretrained/yolov8n.pt")
    parser.add_argument("--epochs",  type=int, default=50)
    parser.add_argument("--batch",   type=int, default=16)
    parser.add_argument("--freeze",  type=int, default=10)
    parser.add_argument("--eval",    action="store_true", help="Only run evaluation")
    parser.add_argument("--eval-weights", default=None, help="Weights for eval mode")
    args = parser.parse_args()

    if args.eval:
        w = args.eval_weights or f"models/finetuned/biu_yolov8_best.pt"
        evaluate_finetuned(args.data, w)
    else:
        finetune(
            data_yaml=args.data,
            pretrained_weights=args.weights,
            epochs=args.epochs,
            batch=args.batch,
            freeze=args.freeze,
        )