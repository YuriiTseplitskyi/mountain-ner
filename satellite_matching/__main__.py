"""Match two images: python -m satellite_matching --image1 A.jpg --image2 B.jpg --algo sift"""

import argparse
import sys
from pathlib import Path

import cv2

from satellite_matching.matcher import ALGORITHMS, draw_matches, load_gray, match_images


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m satellite_matching", description=__doc__)
    parser.add_argument("--image1", type=Path, required=True)
    parser.add_argument("--image2", type=Path, required=True)
    parser.add_argument("--algo", choices=ALGORITHMS, default="sift")
    parser.add_argument("--max-keypoints", type=int, default=5000)
    parser.add_argument("--max-width", type=int, help="shrink the picture to this width")
    parser.add_argument("--out", type=Path, default=Path("matches.png"))
    args = parser.parse_args(argv)

    try:
        result = match_images(
            load_gray(args.image1), load_gray(args.image2), args.algo, args.max_keypoints
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"keypoints: {len(result.keypoints1)} and {len(result.keypoints2)}")
    print(f"matches after ratio test: {len(result.matches)}")
    print(f"inliers after RANSAC: {result.inlier_count} ({result.inlier_ratio:.1%})")
    if result.homography is None:
        print("error: too few matches, no homography found", file=sys.stderr)
        return 1

    picture = draw_matches(result)
    if args.max_width and picture.shape[1] > args.max_width:
        scale = args.max_width / picture.shape[1]
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    encoded, buffer = cv2.imencode(args.out.suffix or ".png", picture)
    if not encoded:
        print(f"error: cannot write {args.out}", file=sys.stderr)
        return 1
    args.out.write_bytes(buffer.tobytes())
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
