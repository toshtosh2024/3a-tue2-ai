"""Cooperative per-case limits for macOS and Linux workers."""
import resource
import sys
from time import monotonic


class Limit(Exception):
    pass


def peak_mib():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024**2 if sys.platform == "darwin" else 1024)


class Budget:
    def __init__(self, seconds, memory_mib):
        self.start = monotonic()
        self.seconds = seconds
        self.memory_mib = memory_mib

    def elapsed(self):
        return monotonic() - self.start

    def check(self):
        if self.elapsed() >= self.seconds:
            raise Limit("time_limit")
        if peak_mib() >= self.memory_mib:
            raise Limit("memory_limit")
