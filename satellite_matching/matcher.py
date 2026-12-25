"""Match two satellite images of the same place and measure how good the match is."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ALGORITHMS = ("sift", "orb")
MIN_POINTS = 4  # a homography has 8 unknowns, so 4 point pairs


@dataclass
class MatchResult:
    image1: np.ndarray
    image2: np.ndarray
    keypoints1: tuple
    keypoints2: tuple
    matches: list  # matches that passed the ratio test
    inliers: np.ndarray  # bool per match: agrees with the homography
    homography: np.ndarray | None  # maps image 1 pixels to image 2 pixels

    @property
    def inlier_count(self) -> int:
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self) -> float:
        return self.inlier_count / len(self.matches) if self.matches else 0.0


def create_detector(algo: str, max_keypoints: int = 5000):
    if algo == "sift":
        return cv2.SIFT_create(
            nfeatures=max_keypoints, contrastThreshold=0.01, edgeThreshold=15, sigma=1.4
        )
    if algo == "orb":
        return cv2.ORB_create(
            nfeatures=max_keypoints, scaleFactor=1.1, nlevels=12, edgeThreshold=15, fastThreshold=30
        )
    raise ValueError(f"Unknown algorithm {algo!r}, use one of {ALGORITHMS}")


def load_gray(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    # cv2.imread cannot open non-ASCII paths on Windows, so decode from bytes
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Not a readable image: {path}")
    return image


def preprocess(image: np.ndarray) -> np.ndarray:
    """Raise local contrast (snow is almost flat) and remove pixel noise."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    return cv2.GaussianBlur(clahe.apply(image), (3, 3), 1.0)


def match_images(
    image1: np.ndarray,
    image2: np.ndarray,
    algo: str = "sift",
    max_keypoints: int = 5000,
    ratio: float = 0.75,
    ransac_threshold: float = 5.0,
) -> MatchResult:
    """Match two grayscale images: keypoints, ratio test, RANSAC homography."""
    detector = create_detector(algo, max_keypoints)
    image1, image2 = preprocess(image1), preprocess(image2)
    keypoints1, descriptors1 = detector.detectAndCompute(image1, None)
    keypoints2, descriptors2 = detector.detectAndCompute(image2, None)

    matches = []
    if descriptors1 is not None and descriptors2 is not None:
        norm = cv2.NORM_L2 if algo == "sift" else cv2.NORM_HAMMING
        for pair in cv2.BFMatcher(norm).knnMatch(descriptors1, descriptors2, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                matches.append(pair[0])

    homography, inliers = None, np.zeros(len(matches), dtype=bool)
    if len(matches) >= MIN_POINTS:
        points1 = np.float32([keypoints1[m.queryIdx].pt for m in matches])
        points2 = np.float32([keypoints2[m.trainIdx].pt for m in matches])
        cv2.setRNGSeed(0)
        homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC, ransac_threshold)
        if homography is not None:
            inliers = mask.ravel().astype(bool)
    return MatchResult(image1, image2, keypoints1, keypoints2, matches, inliers, homography)


def corner_error(homography: np.ndarray | None, expected: np.ndarray, shape: tuple) -> float:
    """Mean distance in pixels between the image corners mapped by the two homographies."""
    if homography is None:
        return float("inf")
    height, width = shape[:2]
    corners = np.float64([[[0, 0], [width, 0], [width, height], [0, height]]])
    difference = cv2.perspectiveTransform(corners, homography) - cv2.perspectiveTransform(
        corners, np.float64(expected)
    )
    return float(np.linalg.norm(difference, axis=2).mean())


def draw_matches(result: MatchResult, limit: int = 60) -> np.ndarray:
    """Both images side by side with up to `limit` inlier matches."""
    order = np.argsort([m.distance for m in result.matches])
    best = [result.matches[i] for i in order if result.inliers[i]][:limit]
    return cv2.drawMatches(
        result.image1, result.keypoints1, result.image2, result.keypoints2, best, None,
        matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )  # fmt: skip
