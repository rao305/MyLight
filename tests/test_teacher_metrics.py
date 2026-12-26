import cv2
import numpy as np

from benchmarks.run_teacher_detector import evaluate


def _pack(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    rows = []
    for domain in ("bdd", "lisa"):
        name = f"{domain}.jpg"
        cv2.imwrite(str(folder / name), np.zeros((32, 32, 3), np.uint8))
        rows.append(
            {
                "path": name,
                "domain": domain,
                "timeofday": "night",
                "boxes": [[0, 0, 10, 10]],
            }
        )
    return rows


def test_teacher_threshold_requires_both_domains(tmp_path):
    rows = _pack(tmp_path)

    def infer(_image):
        return np.array([[0, 0, 10, 10], [20, 20, 30, 30]]), np.array([0.9, 0.2])

    report = evaluate(tmp_path, rows, infer)
    assert report["dev_precision_floor_met"]
    assert report["threshold"] > 0.2
    assert report["metrics"]["bdd"]["overall"]["recall"] == 1.0
    assert report["metrics"]["lisa"]["overall"]["precision"] == 1.0


def test_teacher_fixed_threshold_reports_miss_reason(tmp_path):
    rows = _pack(tmp_path)

    def infer(_image):
        return np.array([[0, 0, 10, 10]]), np.array([0.2])

    report = evaluate(tmp_path, rows, infer, threshold=0.4)
    assert report["dev_precision_floor_met"] is None
    assert report["miss_reasons"] == {
        "bdd/below_score_threshold": 1,
        "lisa/below_score_threshold": 1,
    }
