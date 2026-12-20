"""Train one variant in its own process (GPU memory is released when it ends)."""
import argparse
import sys
import warnings
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--package-parent", required=True)  # folder that contains the 'ultralytics' package
ap.add_argument("--variant", required=True)
ap.add_argument("--model-yaml", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--project", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="0")
a = ap.parse_args()

sys.path.insert(0, a.package_parent)
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from auir_plus import VARIANTS, make_trainer  # noqa: E402
from ultralytics.models.yolo.segment import SegmentationTrainer  # noqa: E402

if __name__ == "__main__":
    v = VARIANTS[a.variant]
    args = dict(
        model=a.model_yaml, data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, seed=a.seed,
        device=a.device, workers=0, optimizer="SGD", close_mosaic=min(v["close_mosaic"], a.epochs // 4),
        project=a.project, name=a.name, exist_ok=True,
        pretrained=a.weights if v["pretrained"] else True,  # True + a YAML model = random init (authors' setting)
    )
    Trainer = SegmentationTrainer if v["plus"] is None else make_trainer(v["plus"])
    Trainer(overrides=args).train()
    print("TRAINING_DONE")
