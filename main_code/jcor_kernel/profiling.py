"""Nested wall-clock measurements with non-overlapping exclusive totals."""
from contextlib import contextmanager
from functools import wraps
from time import perf_counter


class StageTimer:
    def __init__(self):
        self.rows = {}
        self.stack = []

    @contextmanager
    def measure(self, name):
        frame = [perf_counter(), 0.0]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = perf_counter() - frame[0]
            self.stack.pop()
            row = self.rows.setdefault(name, dict(calls=0, inclusive_seconds=0.0, exclusive_seconds=0.0))
            row['calls'] += 1
            row['inclusive_seconds'] += elapsed
            row['exclusive_seconds'] += elapsed - frame[1]
            if self.stack:
                self.stack[-1][1] += elapsed

    def call(self, name, function, *args, **kwargs):
        with self.measure(name):
            return function(*args, **kwargs)


def stage(name):
    def decorate(function):
        @wraps(function)
        def wrapped(self, *args, **kwargs):
            with self._timer.measure(name):
                return function(self, *args, **kwargs)
        return wrapped
    return decorate
