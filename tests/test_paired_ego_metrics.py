import numpy as np
from benchmarks.compare_ego_strict_cv import group_bootstrap, metrics


def test_metrics_keep_movement_support():
    y = np.array([0, 0, 2, 3])
    p = np.array([0, 3, 2, 0])
    result = metrics(y, p)
    assert result["per_class"]["LEFT"]["recall"] == 0.5
    assert result["per_class"]["LEFT"]["precision"] == 0.5
    assert result["per_class"]["RIGHT"]["support"] == 1


def test_bootstrap_samples_locations():
    y = np.array([0, 0, 0])
    before = np.array([3, 3, 3])
    after = np.array([0, 0, 0])
    groups = np.array(["one", "one", "two"])
    result = group_bootstrap(y, before, after, groups, 0, draws=10)
    assert result["locations"] == 2
    assert result["delta_recall_ci95"] == [1.0, 1.0]
