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
