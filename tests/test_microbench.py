import numpy as np


def test_layout_candidates():
    from experiments.benchmark.microbench import products, variants
    pairs = list(products(np.random.default_rng(3)))
    assert len(pairs) == 6
    assert sum(not a.flags.c_contiguous or not b.flags.c_contiguous for _, a, b in pairs) == 4
    a = np.arange(6.).reshape(3, 2).T
    for fn in variants.values():
        np.testing.assert_array_equal(fn(a, a.T), [[20, 26], [26, 35]])


def test_environment():
    from experiments._metadata import metadata
    import platform
    info = metadata(0, 16, {})
    assert info["os"] and info["logical_cpus"] > 0
    if platform.system() == "Windows":
        assert info["ram_bytes"] > 0
        assert {"charging", "ac_status", "power_mode"} <= info.keys()
