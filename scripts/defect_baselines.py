#!/usr/bin/env python3
"""Atlas and EfficientAD inspection of two views of one terminal block.

Run with --help for the training and inspection commands. Thresholds and atlas
regions are supplied by the operator after calibration on real images.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REQUIRED_VIEWS = {"front", "back"}


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def rect_slice(rect: list[int], width: int, height: int) -> tuple[slice, slice]:
    if len(rect) != 4 or any(not isinstance(v, int) for v in rect):
        raise ValueError("Each rectangle must contain integer x, y, width, height")
    x, y, w, h = rect
    if x < 0 or y < 0 or w < 2 or h < 2 or x + w > width or y + h > height:
        raise ValueError(f"Rectangle {rect} is outside the reference image")
    return slice(y, y + h), slice(x, x + w)


def inspect_atlas_view(image_path: Path, spec: dict, base_dir: Path) -> dict:
    reference = read_image(base_dir / spec["reference"])
    observed = read_image(image_path)
    if reference.shape != observed.shape:
        raise ValueError(f"{image_path} must have the same dimensions as its reference")
    height, width = reference.shape[:2]
    gray_ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    gray_img = cv2.cvtColor(observed, cv2.COLOR_BGR2GRAY)
    anchor = rect_slice(spec["anchor"], width, height)
    template = gray_ref[anchor]
    if float(template.std()) < 5:
        raise ValueError("Alignment anchor has too little contrast")
    min_alignment = float(spec["min_alignment"])
    max_shift = float(spec["max_shift_px"])
    if not (-1 <= min_alignment <= 1 and math.isfinite(max_shift) and max_shift >= 0):
        raise ValueError("Invalid alignment thresholds")
    ref_y, ref_x = anchor
    pad = int(math.ceil(max_shift))
    sx0, sy0 = max(0, ref_x.start - pad), max(0, ref_y.start - pad)
    sx1, sy1 = min(width, ref_x.stop + pad), min(height, ref_y.stop + pad)
    match = cv2.matchTemplate(gray_img[sy0:sy1, sx0:sx1], template, cv2.TM_CCOEFF_NORMED)
    _, quality, _, (mx, my) = cv2.minMaxLoc(match)
    dx, dy = (sx0 + mx) - ref_x.start, (sy0 + my) - ref_y.start
    alignment = {
        "quality": float(quality) if math.isfinite(quality) else None,
        "offset_px": [dx, dy],
    }
    if not math.isfinite(quality) or quality < min_alignment or math.hypot(dx, dy) > max_shift:
        return {"decision": "inconclusive", "alignment": alignment, "regions": []}
    matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
    aligned = cv2.warpAffine(gray_img, matrix, (width, height), borderValue=0)
    coverage = cv2.warpAffine(np.full((height, width), 255, np.uint8), matrix, (width, height))
    edge_ref = cv2.Canny(gray_ref, 60, 150)
    edge_img = cv2.Canny(aligned, 60, 150)
    edge_near = cv2.dilate(edge_img, np.ones((5, 5), np.uint8))
    regions = []
    if not spec["regions"]:
        raise ValueError("At least one inspection region is required")
    for region in spec["regions"]:
        area = rect_slice(region["rect"], width, height)
        if np.any(coverage[area] == 0):
            return {"decision": "inconclusive", "alignment": alignment, "regions": regions}
        threshold = float(region["threshold"])
        if not math.isfinite(threshold) or threshold < 0 or threshold > 1:
            raise ValueError("Region threshold must be between 0 and 1")
        if region["method"] == "missing_edges":
            expected = edge_ref[area] > 0
            if int(expected.sum()) < 10:
                raise ValueError(f"Too few reference edges in {region['name']}")
            score = float(np.mean(edge_near[area][expected] == 0))
        elif region["method"] == "difference":
            delta = cv2.absdiff(gray_ref[area], aligned[area])
            pixel_threshold = int(region.get("pixel_threshold", 30))
            if not 1 <= pixel_threshold <= 255:
                raise ValueError("pixel_threshold must be in 1..255")
            score = float(np.mean(delta >= pixel_threshold))
        else:
            raise ValueError(f"Unknown region method: {region['method']}")
        regions.append({"name": region["name"], "score": score, "threshold": threshold, "is_broken": score > threshold})
    return {
        "decision": "broken" if any(region["is_broken"] for region in regions) else "intact",
        "alignment": alignment,
        "regions": regions,
    }


def combine_views(views: dict) -> str:
    decisions = [item["decision"] for item in views.values()]
    if "broken" in decisions:
        return "broken"
    if views.keys() == REQUIRED_VIEWS and all(decision == "intact" for decision in decisions):
        return "intact"
    return "inconclusive"


def atlas_pair(images: dict[str, Path], config: dict, base_dir: Path) -> dict:
    views = {}
    for view, image in images.items():
        try:
            views[view] = inspect_atlas_view(image, config[view], base_dir)
        except (KeyError, TypeError, ValueError, OSError, cv2.error) as exc:
            views[view] = {"decision": "inconclusive", "error": str(exc)}
    return {"decision": combine_views(views), "views": views}


def efficient_view(image_path: Path, spec: dict, base_dir: Path, device: str) -> dict:
    import torch
    from PIL import Image
    from anomalib.models import EfficientAd
    from torchvision.transforms.v2 import Compose, Resize, ToImage, ToDtype

    image = read_image(image_path)
    if "crop" in spec:
        height, width = image.shape[:2]
        image = image[rect_slice(spec["crop"], width, height)]
    threshold = float(spec["threshold"])
    if not math.isfinite(threshold):
        raise ValueError("EfficientAD threshold must be finite")
    image_size = int(spec.get("image_size", 256))
    if image_size < 64:
        raise ValueError("image_size must be at least 64")
    checkpoint = base_dir / spec["checkpoint"]
    model = EfficientAd.load_from_checkpoint(checkpoint, map_location=device, weights_only=False)
    model.eval().to(device)
    transform = Compose([
        ToImage(),
        Resize((image_size, image_size), antialias=True),
        ToDtype(torch.float32, scale=True),
    ])
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction = model.model(tensor)
        score = float(prediction.pred_score.reshape(-1)[0].cpu())
    if not math.isfinite(score):
        raise ValueError("EfficientAD produced a non-finite score")
    return {"decision": "broken" if score > threshold else "intact", "score": score, "threshold": threshold}


def efficient_pair(images: dict[str, Path], config: dict, base_dir: Path, device: str) -> dict:
    views = {}
    for view, image in images.items():
        try:
            views[view] = efficient_view(image, config[view], base_dir, device)
        except Exception as exc:
            views[view] = {"decision": "inconclusive", "error": f"{type(exc).__name__}: {exc}"}
    return {"decision": combine_views(views), "views": views}


def vote(atlas: dict, efficient: dict) -> dict:
    votes = {"atlas": atlas["decision"], "efficientad": efficient["decision"]}
    if "broken" in votes.values():
        decision = "broken"
    elif all(v == "intact" for v in votes.values()):
        decision = "intact"
    else:
        decision = "inconclusive"
    return {"decision": decision, "votes": votes}


def train(args: argparse.Namespace) -> None:
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import EfficientAd
    from anomalib.pre_processing import PreProcessor
    from torchvision.transforms.v2 import Compose, Resize

    if not args.train_good.is_dir() or not args.val_good.is_dir():
        raise ValueError("Provide separate existing --train-good and --val-good directories")
    if args.train_good.resolve() == args.val_good.resolve():
        raise ValueError("Training and validation directories must differ")
    data = Folder(
        name=args.name,
        normal_dir=args.train_good.resolve(),
        normal_test_dir=args.val_good.resolve(),
        test_split_mode="from_dir",
        val_split_mode="same_as_test",
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=0,
    )
    model = EfficientAd(
        imagenet_dir=args.imagenette,
        model_size="small",
        pre_processor=PreProcessor(transform=Compose([Resize((args.image_size, args.image_size), antialias=True)])),
        evaluator=False,
        post_processor=False,
        visualizer=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    engine = Engine(
        accelerator=args.device,
        devices=1,
        max_epochs=args.epochs,
        default_root_dir=args.output.parent / "training",
        enable_progress_bar=False,
        logger=False,
    )
    engine.fit(model=model, datamodule=data)
    engine.trainer.save_checkpoint(str(args.output))
    print(f"Saved trained checkpoint to {args.output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train-efficientad", help="Train one model for one part and view")
    fit.add_argument("--train-good", type=Path, required=True)
    fit.add_argument("--val-good", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--name", default="terminal_block")
    fit.add_argument("--imagenette", type=Path, default=Path("datasets/imagenette"))
    fit.add_argument("--image-size", type=int, default=256)
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    inspect = commands.add_parser("inspect", help="Run atlas, EfficientAD, or both")
    inspect.add_argument("--method", choices=("atlas", "efficientad", "vote"), required=True)
    inspect.add_argument("--config", type=Path, required=True)
    inspect.add_argument("--front", type=Path, required=True)
    inspect.add_argument("--back", type=Path, required=True)
    inspect.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    try:
        if args.command == "train-efficientad":
            if args.epochs < 1 or args.image_size < 64:
                raise ValueError("epochs must be positive and image-size must be at least 64")
            train(args)
            return 0
        config = json.loads(args.config.read_text())
        if not isinstance(config, dict):
            raise ValueError("The inspection configuration must be a JSON object")
        images = {"front": args.front, "back": args.back}
        base_dir = args.config.resolve().parent
        start = time.perf_counter()
        result = {}
        if args.method in ("atlas", "vote"):
            result["atlas"] = atlas_pair(images, config.get("atlas", {}), base_dir)
        if args.method in ("efficientad", "vote"):
            result["efficientad"] = efficient_pair(images, config.get("efficientad", {}), base_dir, args.device)
        if args.method == "vote":
            result["combined"] = vote(result["atlas"], result["efficientad"])
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        print(json.dumps(result, indent=2, allow_nan=False))
        verdict = result["combined"]["decision"] if args.method == "vote" else result[args.method]["decision"]
        return 2 if verdict == "inconclusive" else 0
    except (KeyError, ValueError, OSError, ImportError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
