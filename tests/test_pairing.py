import pytest


def pair():
    return [dict(framework=name, seed=0, blas_threads=4, torch_threads=threads,
                 raw_ms=[value]*50, first_loss=2., inputs="x", initial="weights",
                 dropout=["a","b"], requested_threads=4)
            for name,threads,value in [("avalanche",None,3.),("torch",4,2.)]]


def test_unconfirmed_threads_withhold_ratio():
    from experiments.compare_steps import paired
    for count in [None,1]:
        rows = pair()
        rows[1]["torch_threads"] = count
        assert paired(rows) is None
        rows = pair()
        rows[0]["blas_threads"] = count
        assert paired(rows) is None


def test_unmatched_workload_rejected():
    from experiments.compare_steps import paired
    assert paired(pair()) == 1.5
    for key,value in [("initial","other"), ("inputs","other"), ("dropout",["a","c"]),
                      ("first_loss",2.2), ("raw_ms",[1.]*49), ("raw_ms",[float("nan")]*50)]:
        rows = pair()
        rows[1][key] = value
        with pytest.raises(ValueError):
            paired(rows)
