from __future__ import annotations
from typing import Dict, Tuple, Set, List


class Slice(object):
    def __init__(self, id: int, F: Set[int], C: Dict[int, int], B: Dict[Tuple[int, int], int], t: int, ht: int):
        self._id = id
        self._F = set(F)
        self._C = dict(C)
        self._B = dict(B)
        self._t = int(t)
        self._ht = int(ht)

    # getters
    def get_id(self) -> int:
        return self._id

    def get_F(self) -> Set[int]:
        return self._F

    def get_C(self) -> Dict[int, int]:
        return self._C

    def get_B(self) -> Dict[Tuple[int, int], int]:
        return self._B

    def get_t(self) -> int:
        return self._t

    def get_ht(self) -> int:
        return self._ht

    def get_one(self, t: int) -> bool:
        return self._t <= t < self._t + self._ht

    def get_active_times(self, t: int) -> List[int]:
  
        if self.get_one(t):
            return list(range(0, self._t + self._ht - t))
        elif t < self._t:
            return list(range(self._t - t, self._t + self._ht - t))
        else:
            return []
            
    def get_reconfig_times(self, t: int) -> List[int]:
     
        if self.get_one(t - 1):
            return list(range(0, self._t + self._ht - t))
        elif t - 1 < self._t:
            return list(range(self._t + 1 - t, self._t + self._ht - t))
        else:
            return []

    # setters
    def set_ht(self, val: int):
        self._ht = int(val)

    def set_t(self, val: int):
        self._t = int(val)


class URLLC(Slice):
    def __init__(self, id, F, C, B, t, ht):
        super().__init__(id, F, C, B, t, ht)
        self._d_max = 25
        self._pr = 1

    def get_d_max(self) -> int:
        return self._d_max

    def get_pr(self) -> int:
        return self._pr


class EMBB(Slice):
    def __init__(self, id, F, C, B, t, ht):
        super().__init__(id, F, C, B, t, ht)
        self._d_max = 50
        self._pr = 0.8

    def get_d_max(self) -> int:
        return self._d_max

    def get_pr(self) -> int:
        return self._pr

