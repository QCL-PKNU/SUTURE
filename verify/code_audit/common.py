import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import trajlib as tl
import chanbuild as cb
STORE_SOFT = os.path.join(ROOT, "results", "channels_soft.pkl")
HERE = os.path.dirname(os.path.abspath(__file__))


class Poison:
    """Any use raises: proves an object is never touched."""
    def _boom(self, *a, **k):
        raise AssertionError("POISONED OBJECT WAS READ")
    __getitem__ = __len__ = __iter__ = __array__ = __float__ = __add__ = __mul__ = _boom
    __radd__ = __rmul__ = __call__ = __bool__ = __lt__ = __gt__ = __eq__ = __hash__ = _boom
    def __getattr__(self, name):
        raise AssertionError(f"POISONED OBJECT WAS READ (.{name})")


class TrapMeta(dict):
    """dict that logs which keys were read."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.read = []
    def __getitem__(self, k):
        self.read.append(k); return super().__getitem__(k)
    def get(self, k, d=None):
        self.read.append(k); return super().get(k, d)
    def setdefault(self, k, d=None):
        self.read.append(k); return super().setdefault(k, d)
    def __contains__(self, k):
        self.read.append(k); return super().__contains__(k)
