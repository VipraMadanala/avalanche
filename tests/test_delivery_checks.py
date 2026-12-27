from pathlib import Path

import numpy as np
import pytest


def test_overlap():
    from experiments.delivery_checks import overlap
    truth = np.arange(7)
    wrong = [{0,1,2}, {0,2,3}, {0,1,4,5}]
    predictions = [truth + np.isin(truth, list(ids)) for ids in wrong]
    stats = overlap(truth, predictions)
    assert stats["all_three"] == 1 and stats["any_seed"] == 6
    assert stats["exactly_two"] == 2 and stats["exactly_one"] == 3
    assert stats["pairwise"] == {"0-1": 2, "0-2": 2, "1-2": 1}


def test_measurement_guard():
    from experiments.delivery_checks import check_power
    for bad in ({}, {"ac_status": 0, "power_mode": "Best performance"},
                {"ac_status": 1, "power_mode": "Balanced"}):
        with pytest.raises(RuntimeError):
            check_power(bad)


def test_saved_labels_match_mistake_indices():
    from experiments.delivery_checks import saved_overlap
    root = Path(__file__).resolve().parents[1]/"results/mlp_mnist"
    result = saved_overlap(root)
    assert sum(result["counts"]) == (result["exactly_one"]+2*result["exactly_two"]
                                     +3*result["all_three"])
