import csv
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from satellite_matching.__main__ import main
from satellite_matching.benchmark import DATA_DIR, evaluate_pair, find_pairs
from satellite_matching.matcher import corner_error, load_gray, match_images

ROOT = Path(__file__).parents[1]
KNOWN = np.array([[0.95, -0.12, 60.0], [0.10, 0.97, -20.0], [2e-5, 1e-5, 1.0]])


@pytest.fixture(scope="module")
def photo():
    return load_gray(find_pairs(DATA_DIR)["Vyhoda"][0])


@pytest.mark.parametrize("algo", ["sift", "orb"])
def test_recovers_a_known_homography(photo, algo):
    height, width = photo.shape
    warped = cv2.warpPerspective(photo, KNOWN, (width, height))
    result = match_images(photo, warped, algo)
    assert corner_error(result.homography, KNOWN, photo.shape) < 2
    assert result.inlier_ratio > 0.9


def test_unrelated_images_get_few_inliers(photo):
    noise = np.random.default_rng(0).integers(0, 256, photo.shape, dtype=np.uint8)
    result = match_images(photo, noise, "sift")
    assert result.inlier_count < 10


def test_flat_image_gives_no_homography(photo):
    result = match_images(photo, np.full_like(photo, 255), "sift")
    assert result.homography is None
    assert result.inlier_count == 0
    assert result.inlier_ratio == 0


def test_corner_error_of_a_shift_and_of_no_homography():
    shift = np.array([[1.0, 0, 3], [0, 1, 4], [0, 0, 1]])
    assert corner_error(shift, np.eye(3), (100, 200)) == pytest.approx(5)
    assert corner_error(None, np.eye(3), (100, 200)) == float("inf")


def test_snowy_pair_aligns_with_sift_but_not_with_orb():
    paths = find_pairs(DATA_DIR)["Random"]
    assert evaluate_pair(*paths, "sift")["aligned"] == "yes"
    assert evaluate_pair(*paths, "orb")["aligned"] == "no"


def test_unknown_algorithm(photo):
    with pytest.raises(ValueError, match="Unknown algorithm"):
        match_images(photo, photo, "surf")


def test_find_pairs_needs_two_images(tmp_path):
    (tmp_path / "place").mkdir()
    with pytest.raises(ValueError, match="exactly 2"):
        find_pairs(tmp_path)


def test_cli_writes_the_picture(tmp_path, capsys):
    image1, image2 = find_pairs(DATA_DIR)["Vyhoda"]
    out = tmp_path / "new" / "matches.png"
    code = main(
        ["--image1", str(image1), "--image2", str(image2), "--max-width", "800", "--out", str(out)]
    )
    assert code == 0
    assert load_gray(out).shape[1] == 800
    assert "inliers after RANSAC" in capsys.readouterr().out


def test_cli_bad_paths(tmp_path, capsys):
    image1, _ = find_pairs(DATA_DIR)["Vyhoda"]
    assert main(["--image1", "missing.jpg", "--image2", str(image1)]) == 2
    assert "Image not found: missing.jpg" in capsys.readouterr().err
    broken = tmp_path / "broken.jpg"
    broken.write_text("not an image")
    assert main(["--image1", str(image1), "--image2", str(broken)]) == 2
    assert "Not a readable image" in capsys.readouterr().err


def test_readme_table_equals_results_file():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    with (ROOT / "results/matching.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            pair, algo, *numbers = row.values()
            assert re.search(
                rf"^\| {pair} \| [^|]+ \| {algo} \| {re.escape(' | '.join(numbers))} \|$",
                readme,
                re.MULTILINE,
            )
