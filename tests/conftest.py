import pytest

from avalanche import backend as be


BACKENDS = ["numpy"]


@pytest.fixture(params=BACKENDS)
def backend(request):
    previous = be.get_backend_name()
    be.set_backend(request.param)
    try:
        yield request.param
    finally:
        be.set_backend(previous)


@pytest.fixture(scope="session")
def evidence_root(tmp_path_factory):
    from experiments.records import export

    return export(tmp_path_factory.mktemp("published")/"inputs")
