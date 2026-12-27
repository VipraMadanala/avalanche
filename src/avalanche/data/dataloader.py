"""Reproducible host batches with a resumable cursor."""

from copy import deepcopy
from operator import index

from avalanche import backend as be


class DataLoader:
    """Gather matching rows from (N,...) inputs and labels into batches (B,...)."""

    def __init__(self, x, y, batch_size, shuffle, drop_last=False, rng_name="data"):
        self.x, self.y = be.np.asarray(x), be.np.asarray(y)
        self.batch_size = index(batch_size)
        if len(x) != len(y) or self.batch_size < 1:
            raise ValueError("Expected equal sample counts and a positive batch size")
        self.shuffle, self.drop_last = shuffle, drop_last
        self.rng = be.rng_for(rng_name)
        self._order = None
        self._cursor = 0

    def __len__(self):
        count, extra = divmod(len(self.x), self.batch_size)
        return count + int(bool(extra) and not self.drop_last)

    def __iter__(self):
        n = len(self.x)
        if self._order is None:
            self._order = self.rng.permutation(n) if self.shuffle else be.np.arange(n)
        stop = min(n, len(self)*self.batch_size)
        while self._cursor < stop:
            end = min(self._cursor+self.batch_size, stop)
            ids = self._order[self._cursor:end]
            # A checkpoint taken immediately on receipt must resume after this batch.
            self._cursor = end
            if end == stop:
                self._order, self._cursor = None, 0
            yield self.x[ids], self.y[ids]
            if end == stop:
                return
        self._order, self._cursor = None, 0

    def state_dict(self):
        return deepcopy(dict(rng=self.rng.bit_generator.state, order=self._order,
                             cursor=self._cursor, n=len(self.x), batch=self.batch_size,
                             shuffle=self.shuffle, drop_last=self.drop_last))

    def load_state_dict(self, state):
        config = (len(self.x), self.batch_size, self.shuffle, self.drop_last)
        if config != tuple(state[k] for k in ("n", "batch", "shuffle", "drop_last")):
            raise ValueError("Incompatible loader")
        self.rng.bit_generator.state = state["rng"]
        self._order, self._cursor = deepcopy(state["order"]), state["cursor"]
