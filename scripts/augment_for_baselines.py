#!/usr/bin/env python3
"""Augment collected defect pairs into the folder layout expected by defect_baselines.py.

For each color, good pairs are split: one kept as val_good (original), the rest
augmented ~15x into train_good. Defective pairs are copied as-is to val_defective
for threshold calibration. Atlas reference images and a starter config.json are
also written — adjust the pixel rectangles in config.json after inspecting the images.

Usage:
    uv run python scripts/augment_for_baselines.py
    uv run python scripts/augment_for_baselines.py --pairs captures/defect-pairs --output captures/defect-baselines
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIEWS = ("front", "back")


def augmented_variants(img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Return (name, image) augmentation variants of img."""
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    variants = []

    def add(name: str, out: np.ndarray) -> None:
        variants.append((name, np.clip(out, 0, 255).astype(np.uint8)))

    add("hflip", cv2.flip(img, 1))
    add("vflip", cv2.flip(img, 0))
    add("hvflip", cv2.flip(img, -1))

    for delta, tag in ((40, "bright"), (-40, "dark")):
        add(tag, img.astype(np.int16) + delta)

    for alpha, tag in ((1.35, "contrast_hi"), (0.75, "contrast_lo")):
        add(tag, (img.astype(np.float32) * alpha))

    for angle, tag in ((3, "rot_cw"), (-3, "rot_ccw"), (5, "rot_cw5"), (-5, "rot_ccw5")):
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        add(tag, cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101))

    noise = np.random.normal(0, 12, img.shape).astype(np.float32)
    add("noise", img.astype(np.float32) + noise)

    bright_hflip = cv2.flip(img, 1).astype(np.int16) + 30
    add("bright_hflip", bright_hflip)

    dark_vflip = cv2.flip(img, 0).astype(np.int16) - 30
    add("dark_vflip", dark_vflip)

    M_rot3 = cv2.getRotationMatrix2D((cx, cy), 3, 1.0)
    rot3 = cv2.warpAffine(img, M_rot3, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    add("rot_noise", rot3.astype(np.float32) + np.random.normal(0, 8, img.shape).astype(np.float32))

    return variants


def save_jpg(path: Path, img: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


def atlas_config(color: str, front_shape: tuple, back_shape: tuple) -> dict:
    fh, fw = front_shape[:2]
    bh, bw = back_shape[:2]

    def center_rect(w: int, h: int, rw: int, rh: int) -> list[int]:
        return [w // 2 - rw // 2, h // 2 - rh // 2, rw, rh]

    return {
        "_note": (
            "Adjust anchor and region rectangles [x, y, width, height] "
            "to match your actual images before running the atlas."
        ),
        "atlas": {
            "front": {
                "reference": "atlas/front_reference.jpg",
                "anchor": center_rect(fw, fh, int(fw * 0.09), int(fh * 0.07)),
                "min_alignment": 0.7,
                "max_shift_px": 40,
                "regions": [
                    {
                        "name": "top_area",
                        "rect": center_rect(fw, int(fh * 0.3), int(fw * 0.3), int(fh * 0.12)),
                        "method": "missing_edges",
                        "threshold": 0.3,
                    },
                    {
                        "name": "center_area",
                        "rect": center_rect(fw, fh, int(fw * 0.3), int(fh * 0.12)),
                        "method": "difference",
                        "pixel_threshold": 30,
                        "threshold": 0.25,
                    },
                ],
            },
            "back": {
                "reference": "atlas/back_reference.jpg",
                "anchor": center_rect(bw, bh, int(bw * 0.12), int(bh * 0.1)),
                "min_alignment": 0.7,
                "max_shift_px": 30,
                "regions": [
                    {
                        "name": "back_center",
                        "rect": center_rect(bw, bh, int(bw * 0.3), int(bh * 0.15)),
                        "method": "missing_edges",
                        "threshold": 0.3,
                    }
                ],
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=ROOT / "captures" / "defect-pairs")
    parser.add_argument("--output", type=Path, default=ROOT / "captures" / "defect-baselines")
    args = parser.parse_args()

    pairs_dir: Path = args.pairs
    out_dir: Path = args.output

    # Group pairs by color
    by_color: dict[str, list[Path]] = {}
    for meta_path in sorted(pairs_dir.glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        color = meta["color"]
        condition = meta["condition"]
        pair_dir = meta_path.parent
        by_color.setdefault(color, [])
        by_color[color].append((condition, pair_dir))

    for color, pairs in by_color.items():
        good = [p for cond, p in pairs if cond == "good"]
        defective = [p for cond, p in pairs if cond == "defective"]
        print(f"\n{color}: {len(good)} good, {len(defective)} defective")

        if not good:
            print(f"  Skipping {color} — no good pairs to use as reference/training.")
            continue

        color_dir = out_dir / color

        # Use first good pair as atlas reference and val
        ref_pair = good[0]
        train_good = good[1:] if len(good) > 1 else good  # augment all if only one

        # Copy atlas references
        for view in VIEWS:
            src = ref_pair / f"{view}.jpg"
            dst = color_dir / "atlas" / f"{view}_reference.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"  Atlas references -> {color_dir / 'atlas'}")

        # Val good: original images from ref pair
        for view in VIEWS:
            src = ref_pair / f"{view}.jpg"
            dst = color_dir / view / "val_good" / f"{ref_pair.name}.jpg"
            save_jpg(dst, cv2.imread(str(src)))
        print(f"  Val good (original): {ref_pair.name}")

        # Train good: augmented versions
        aug_count = 0
        sources = train_good if train_good else good
        for pair_dir in sources:
            for view in VIEWS:
                src_img = cv2.imread(str(pair_dir / f"{view}.jpg"))
                if src_img is None:
                    print(f"  Warning: could not read {pair_dir / view}.jpg")
                    continue
                # Include original
                save_jpg(color_dir / view / "train_good" / f"{pair_dir.name}_orig.jpg", src_img)
                for aug_name, aug_img in augmented_variants(src_img):
                    save_jpg(color_dir / view / "train_good" / f"{pair_dir.name}_{aug_name}.jpg", aug_img)
                    aug_count += 1
        print(f"  Train good: {aug_count // len(VIEWS)} augmented images per view")

        # Val defective: copy as-is for threshold calibration
        for pair_dir in defective:
            for view in VIEWS:
                src = pair_dir / f"{view}.jpg"
                dst = color_dir / view / "val_defective" / f"{pair_dir.name}.jpg"
                save_jpg(dst, cv2.imread(str(src)))
        print(f"  Val defective: {len(defective)} pairs copied")

        # Write atlas config
        front_shape = cv2.imread(str(ref_pair / "front.jpg")).shape
        back_shape = cv2.imread(str(ref_pair / "back.jpg")).shape
        config = atlas_config(color, front_shape, back_shape)
        config_path = color_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"  Config -> {config_path}  (adjust rectangles before running atlas)")

        (color_dir / "models").mkdir(parents=True, exist_ok=True)

    print(f"\nDone. Output at {out_dir}")
    print("Next: adjust the [x, y, width, height] rectangles in each config.json,")
    print("then run:  uv run python scripts/defect_baselines.py inspect --method atlas \\")
    print("             --config captures/defect-baselines/<color>/config.json \\")
    print("             --front <front.jpg> --back <back.jpg>")


if __name__ == "__main__":
    main()
