import csv
import numpy as np
import pytest

from avalanche import Tensor, nn, optim, backend as be


def test_resume_loader():
    from avalanche.data.dataloader import DataLoader
    x = np.arange(17)
    def make():
        return DataLoader(x, 2*x, 5, True)
    be.seed(19)
    loader = make()
    assert len(loader) == 4
    it = iter(loader)
    first = next(it)
    state = loader.state_dict()
    tail = list(it)
    for a, b in [first, *tail]:
        np.testing.assert_array_equal(b, 2*a)
    full = np.concatenate([first[0], *(a for a, _ in tail)])
    np.testing.assert_array_equal(np.sort(full), x)
    second = np.concatenate([a for a, _ in loader])
    assert not np.array_equal(second, full)
    be.seed(98)
    resumed = make()
    resumed.load_state_dict(state)
    np.testing.assert_array_equal(np.concatenate([a for a, _ in resumed]), full[5:])
    np.testing.assert_array_equal(np.concatenate([a for a, _ in resumed]), second)
    be.seed(19)
    np.testing.assert_array_equal(np.concatenate([a for a, _ in make()]), full)
    dropped = DataLoader(x, x, 5, False, drop_last=True)
    assert len(dropped) == 3
    np.testing.assert_array_equal(np.concatenate([a for a, _ in dropped]), x[:15])
    with pytest.raises(ValueError):
        DataLoader(x, x[:-1], 5, True)


def test_metrics(tmp_path):
    from avalanche.utils.metrics_log import MetricsLog
    path = tmp_path / "log.csv"
    MetricsLog(path).write(1, 2., .2, 1., .5, .01, 3.)
    MetricsLog(path).write(2, 1., .4, .5, .6, .001, 4.)
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == "epoch train_loss train_acc val_loss val_acc lr epoch_time_s".split()
    assert len(rows) == 3 and rows[2][0] == "2"


def test_checkpoint_resume(tmp_path):
    from avalanche.data.dataloader import DataLoader
    from avalanche.utils.serialization import save, load
    x = np.arange(72, dtype=np.float32).reshape(24, 3)/30
    data = DataLoader(x, np.arange(24)%2, 4, True)
    model = nn.Sequential(nn.Linear(3, 12), nn.Dropout(.25), nn.Linear(12, 2))
    opt = optim.Adam(model.parameters())
    schedule = optim.StepLR(opt, 1, .5)

    def epoch():
        for xb, yb in data:
            opt.zero_grad()
            nn.CrossEntropyLoss()(model(Tensor(xb)), yb).backward()
            opt.step()
        schedule.step()

    epoch()
    path = tmp_path / "ckpt.npz"
    save(path, dict(net=model.state_dict(), opt=opt.state_dict(), sched=schedule.state_dict(),
                    data=data.state_dict(), rng=model[1].rng.bit_generator.state))
    epoch()
    expected = model.state_dict()
    restored = load(path)
    model.load_state_dict(restored["net"])
    opt.load_state_dict(restored["opt"])
    schedule.load_state_dict(restored["sched"])
    data.load_state_dict(restored["data"])
    model[1].rng.bit_generator.state = restored["rng"]
    epoch()
    assert schedule.epoch == 2
    for name, p in model.named_parameters():
        assert p.numpy().tobytes() == expected[name].tobytes()
    save(path, expected)
    model.load_state_dict(load(path))
    with pytest.raises((TypeError, ValueError)):
        save(path, {"bad": np.array([object()])})
    assert load(path).keys() == expected.keys()


def test_transient_checkpoint_lock(tmp_path, monkeypatch):
    from avalanche.utils import serialization
    replace = serialization.os.replace
    calls = []

    def busy_once(src, dst):
        calls.append(dst)
        if len(calls) == 1:
            raise PermissionError("temporarily locked")
        replace(src, dst)

    monkeypatch.setattr(serialization.os, "replace", busy_once)
    path = tmp_path / "checkpoint.npz"
    serialization.save(path, {"step": 3})
    assert serialization.load(path) == {"step": 3}
