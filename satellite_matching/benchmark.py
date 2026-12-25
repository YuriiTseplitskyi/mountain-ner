"""Run SIFT and ORB on every bundled image pair and print the result table.

Both images of a pair were exported for the same map window, so the true homography
is a plain resize from one image size to the other. The corner error compares the
estimated homography with it and does not depend on the matcher's own inlier count.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from satellite_matching.matcher import ALGORITHMS, corner_error, load_gray, match_images

DATA_DIR = Path(__file__).parent / "data"
ALIGNED_BELOW = 5.0  # pixels, same as the RANSAC threshold
COLUMNS = [
    "pair", "algo", "matches", "inliers", "inlier_ratio", "corner_error_px", "aligned"
]  # fmt: skip


def find_pairs(data_dir: Path) -> dict[str, tuple[Path, Path]]:
    pairs = {}
    for folder in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        images = sorted(folder.glob("*.jpg"))
        if len(images) != 2:
            raise ValueError(f"{folder} must hold exactly 2 .jpg files, found {len(images)}")
        pairs[folder.name] = (images[0], images[1])
    return pairs


def evaluate_pair(path1: Path, path2: Path, algo: str, max_keypoints: int = 5000) -> dict:
    image1, image2 = load_gray(path1), load_gray(path2)
    result = match_images(image1, image2, algo, max_keypoints)
    resize = np.diag([image2.shape[1] / image1.shape[1], image2.shape[0] / image1.shape[0], 1.0])
    error = corner_error(result.homography, resize, image1.shape)
    return {
        "algo": algo,
        "matches": len(result.matches),
        "inliers": result.inlier_count,
        "inlier_ratio": round(result.inlier_ratio, 3),
        "corner_error_px": round(error, 1),
        "aligned": "yes" if error < ALIGNED_BELOW else "no",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SIFT and ORB on every bundled image pair")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--max-keypoints", type=int, default=5000)
    parser.add_argument("--out", type=Path, help="also write the table to this CSV file")
    args = parser.parse_args()

    rows = [
        {"pair": name} | evaluate_pair(*paths, algo, args.max_keypoints)
        for name, paths in find_pairs(args.data).items()
        for algo in ALGORITHMS
    ]
    print("| " + " | ".join(COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for row in rows:
        print("| " + " | ".join(str(row[c]) for c in COLUMNS) + " |")
    if args.out:
        with args.out.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
