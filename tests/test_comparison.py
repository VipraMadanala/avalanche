"""Synthetic checks for the isolated validation reference and paired CPU measurements."""
import numpy as np
import pytest

from experiments.train_mlp_mnist import Plan, build


def test_reference_initialization_and_two_dropout_streams():
    torch = pytest.importorskip("torch")
    from experiments.compare_pytorch import reference
    from avalanche import Tensor
    a = build(Plan(seed=2))
    model = reference(build(Plan(seed=2)))
    for i in [1, 4, 7]:
        np.testing.assert_array_equal(model[i].weight.detach().numpy().T, a[i].weight.numpy())
    rng = np.random.default_rng(5)
    for size in [128, 88]:
        x = rng.normal(size=(size,28,28)).astype(np.float32)
        z = model(torch.from_numpy(x)).detach().numpy()
        np.testing.assert_allclose(z, a(Tensor(x)).numpy(), atol=2e-5, rtol=1e-5)
    model.eval()
    with torch.no_grad():
        np.testing.assert_array_equal(model(torch.from_numpy(x)), model(torch.from_numpy(x)))


def test_initial_check_rejects_shifted_logits():
    from experiments.compare_pytorch import check_initial
    a = np.ones((128,10), np.float32)
    record = dict(first_logits=a[0].tolist(), first_label=2, loss=2.5)
    check_initial(a, a, 2.5, 2.5, 2, record)
    for i in [0, 127]:
        b = a.copy()
        b[i,3] += .01
        with pytest.raises(AssertionError):
            check_initial(a, b, 2.5, 2.5, 2, record)
    with pytest.raises(AssertionError):
        check_initial(a, a, 2.5, 2.6, 2, record)


def test_archived_schedule():
    from experiments.compare_pytorch import archive
    for seed in range(3):
        _, rates, acc = archive(seed)
        assert len(rates) == 20 and rates[0] == .001 and rates[-1] > 0
        assert .98 < acc < .99
