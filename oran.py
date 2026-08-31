class Oran(object):
    def __init__(self, ecs: list[int], rc: int, fhs: list[dict], mhs: list[dict]):
        """
            ECs: list of available CPUs of ECs, where each EC is identified by its index in the list
            RC: available CPU of Regional Cloud
            FHs: list of Fronthaul links, where each element is a dictionary with keys the available bandwidth capacity,
                denoted by bw, and the transmission delay, denoted by "del", indexed in the same way as the ECs.
            MHs: list of Midhaul links, where each element is a dictionary with keys the available bandwidth capacity,
                denoted by bw, and the transmission delay, denoted by "del", indexed in the same way as the ECs. 
        """    
        self._ecs = ecs
        self._rc = rc
        self._fhs = fhs
        self._mhs = mhs
    def get_ecs(self) -> list[int]:
        return self._ecs
    def get_rc(self) -> int:
        return self._rc
    def get_fhs(self) -> list[dict]:
        return self._fhs
    def get_mhs(self) -> list[dict]:
        return self._mhs