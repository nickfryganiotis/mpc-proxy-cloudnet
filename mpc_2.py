import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from oran import Oran
from slice import Slice, URLLC, EMBB
import copy
from model_2 import model

class MPC(object):
    def __init__(
        self,
        seed: int,
        t0: int,
        H: int,
        oran_arch: Oran,
        test: int,
        config: dict,
        reall: int = 1,
        n_binary: int = 2,
        L: int = None
    ):
        self._rng = np.random.default_rng(np.random.MT19937(seed=seed))
        self._t0 = t0
        self._H = 1
        self._oran_arch = oran_arch
        self._test = test
        self._reall = reall
        self._n_binary = n_binary
        self._config = config
        self._next = {}  # Αποθηκεύω την πρόβλεψη για το επόμενο βήμα
        self._L = L if L is not None else H  # Αν δεν δοθεί, δεν κάνουμε groupping

        with open(os.path.join(os.getcwd(), f"datasets/test_{self._test}.pkl"), "rb") as f:
            self._slice_dataset = pickle.load(f)

        for s in self._slice_dataset:
            s["accepted"] = np.zeros(self._H).astype(int)

        # REAL ids (dataset slices only) 
        self._real_ids = set(int(s["id"]) for s in self._slice_dataset)
        self._max_id = max([s["id"] for s in self._slice_dataset]) if self._slice_dataset else -1

        nECs = len(self._oran_arch.get_ecs())

        self._state = {
            "X": {int(s["id"]): 0 for s in self._slice_dataset},
            "x": {(int(s["id"]), f, e): 0
                  for s in self._slice_dataset
                  for f in s["vnfs"]
                  for e, _ in enumerate(self._oran_arch.get_ecs())},
            "y": {(int(s["id"]), f): 0
                  for s in self._slice_dataset
                  for f in s["vnfs"]},
            "C": np.zeros(nECs, dtype=float),
            "B": np.zeros(nECs, dtype=float),
        }

        self._mpc_results = []

    # helpers
    @staticmethod
    def _b01(val: float) -> int:
        return int(round(float(val)))
    
    def time_groupping(self, t: int) -> list[list[int]]:
        """Groups a list of time steps into L buckets, forcing the first bucket
        to have exactly 1 element, and distributing the rest so that later 
        buckets are larger than earlier ones by at most 1 element.
        
        Args:
            T: The list of time steps.
            L: The target number of buckets.
            
        Returns:
            A list of L sublists containing the grouped time steps.
        """
        T = list(range(0, self._H - t))  # Remaining time steps in the horizon
        # Edge case: Invalid inputs or single-bucket requests
        if not T or self._L <= 1:
            return []
            
        # Edge case: If we have fewer items than buckets, separate them individually
        if len(T) <= self._L:
            return [[t] for t in T]

        # 1. Isolate the rest of the elements and remaining buckets
        remaining_elements = T[1:]
        remaining_buckets = self._L - 1
        
        # 2. Use divmod to find the base size and leftovers.
        # By filling the LAST buckets with the leftovers, we achieve the 
        # increasing size distribution you need.
        base_size, leftovers = divmod(len(remaining_elements), remaining_buckets)
        
        # We will build the later buckets in reverse order, then flip them
        other_groups = []
        end_idx = len(remaining_elements)
        
        for i in range(remaining_buckets):
            # The first iterations of this loop represent the LAST buckets.
            # So, we give them the leftover elements first.
            bucket_size = base_size + (1 if i < leftovers else 0)
            
            start_idx = end_idx - bucket_size
            other_groups.append(remaining_elements[start_idx:end_idx])
            
            # Move our right-side pointer to the left
            end_idx = start_idx
            
        # 3. Since we built the remaining buckets from last to second, 
        # reverse them to restore correct chronological order.
        other_groups.reverse()
        
        # 4. Combine the locked first bucket with the rest
        return [[T[0]]] + other_groups

                    
    def select_subset_W(self, slices: list[Slice], d_percentage: float, t: int) -> set:
        if not slices:
            return set()

        total = len(slices)
        d = max(1, int(np.ceil(d_percentage * total)))
        
        mode = self._config.get("selection_mode", "heuristic")

        if mode == "random":
            chosen_slices = self._rng.choice(slices, size=d, replace=False)
            return {int(s.get_id()) for s in chosen_slices}
        
        scored = []

        for s in slices:
            sid = int(s.get_id())
            val_X = float(self._state["X"].get(sid, 0.0))

            is_real = 1 if sid in self._real_ids else 0
            is_new_now = 1 if (s.get_one(t) and not s.get_one(t - 1)) else 0
            has_shift = 1 if self.has_shifted_prediction(s) else 0
            not_admitted = 1 if val_X < 0.5 else 0

            cpu_load = float(sum(float(v) for v in s.get_C().values()))
            bw_load = float(sum(float(v) for v in s.get_B().values()))
            pr = float(s.get_pr())

            rank_key = (
                is_new_now,
                1 - has_shift,
                not_admitted,
                cpu_load,
                bw_load,
                pr,
            )

            scored.append((sid, rank_key))

        scored.sort(key=lambda x: x[1], reverse=True)

        return {sid for sid, _ in scored[:d]}
    
    def build_shifted_now(self, s: Slice) -> dict:
        sid = int(s.get_id())
        nECs = len(self._oran_arch.get_ecs())
        F = [int(f) for f in s.get_F()]

        # Αν υπάρχει αποθηκευμένη πρόβλεψη από το προηγούμενο timestep
        if sid in self._next:
            return self._next[sid]
        # # αν δεν υπάρχει shifted prediction, χρησιμοποίησε το current state
        # return {
        #     "X0": float(self._state["X"].get(sid, 0.0)),
        #     "y0": {f: float(self._state["y"].get((sid, f), 0.0)) for f in F},
        #     "x0": {(f, e): float(self._state["x"].get((sid, f, e), 0.0))
        #            for f in F for e in range(nECs)}
        # }
            
    def has_shifted_prediction(self, s: Slice) -> bool:
        sid = int(s.get_id())
        return sid in self._next

    def store_next_prediction(self, solution: dict, slices: list[Slice], time_groups: list[list[int]], t: int) -> None:
        nECs = len(self._oran_arch.get_ecs())
        
        new_next = {}

        for s in slices:
            sid = int(s.get_id())
            # keep solutions only for realized slices
            if sid not in self._real_ids:
                continue
            F = [int(f) for f in s.get_F()]
            new_next[sid] = {
                "X": dict(),
                "y": {f: dict() for f in F},
                "x": {(f, e): dict()
                      for f in F for e in range(nECs)}
            }
            for i, time_group in enumerate(time_groups):
                # skip the decision time-step, we want to keep only future predictions
                if i == 0:
                    if (sid, 0) in solution["X"] and sid in self._next:
                        del self._next[sid]
                    continue
                if (sid, i) in solution["X"]:
                    for time in time_group:
                        if s.get_one(t + time):
                            new_next[sid]["X"][t + time] = solution["X"].get((sid, i), 0.0)
                            for f in F:
                                new_next[sid]["y"][f][time + t] = solution["y"].get((sid, f, i), 0.0)
                                for e in range(nECs):
                                    new_next[sid]["x"][(f, e)][time + t] = solution["x"].get((sid, f, e, i), 0.0)
                # else:
                #     for _ in time_group:
                #         new_next[sid]["X"].append(0)
                #         for f in F:
                #             new_next[sid]["y"][f].append(0)
                #             for e in range(nECs):
                #                 new_next[sid]["x"][(f, e)].append(0)
            # if slice doesn't belong to the solution for any future time group, we don't need to keep it in next
            if not new_next[sid]["X"]:
                del new_next[sid]
            # if we already have a shifthed prediction for the slice and does not belong to the free variables of the solution, shift the prediction
            if sid not in new_next and self.has_shifted_prediction(s):
                new_next[sid] = copy.deepcopy(self._next[sid])
                if t in new_next[sid]["X"]:
                    del new_next[sid]["X"][t]
                    for f in F:
                        del new_next[sid]["y"][f][t]
                    for f in F:
                        for e in range(nECs):
                            del new_next[sid]["x"][(f,e)][t]
                # new_next[sid] = {
                #     "X": self._next[sid]["X"][1:],
                #     "y": {f: self._next[sid]["y"][f][1:] for f in F},
                #     "x": {(f, e): self._next[sid]["x"][(f, e)][1:]
                #           for f in F for e in range(nECs)}
                # }
                if not new_next[sid]["X"]:
                    del new_next[sid]
            # if sid == 3 and t==2:
            #     with open("test.txt", "w") as f:
            #         # Extracts the value for each valid (sid, i) key
            #         f.write(f"{new_next[sid]}")
            # if sid == 3 and t==1:
            #     with open("test.txt", "w") as f:
            #         values = [solution["X"][(sid, i)] for i in range(len(time_groups)) if (sid, i) in solution["X"]]
            #         f.write(f"{values}, {s.get_t()}, {s.get_ht()}")
                            # if sid == 3 and sid in new_next and sid not in self._next:
            #     with open("test.txt", "w") as f:
            #         # Extracts the value for each valid (sid, i) key
            #         f.write(f"{new_next[3]}")
        self._next = copy.deepcopy(new_next)   
        
    #υπολογίζω C B με βάση το current state for real slices
    def recompute_CB(self, t: int) -> None:
        nECs = len(self._oran_arch.get_ecs())
        C_new = np.zeros(nECs, dtype=float)
        B_new = np.zeros(nECs, dtype=float)

        for sd in self._slice_dataset:
            sid = int(sd["id"])
            ts = int(sd["ts"])
            ht = int(sd["hts"])

            # only REAL slices, only those active at current t
            if not (ts <= t < ts + ht):
                continue

            cpu_d = sd["cpu"]  
            bw_d = sd["bw"]  

            for e in range(nECs):
                for f, cpu in cpu_d.items():
                    C_new[e] += float(self._state["x"].get((sid, int(f), e), 0.0)) * float(cpu)
                B_new[e] += float(self._state["x"].get((sid, 0, e), 0.0)) * float(bw_d.get((-1, 0), 0.0))

        self._state["C"] = C_new
        self._state["B"] = B_new

    # release ended dataset slices
    def release_ended(self, t: int) -> int:
        nECs = len(self._oran_arch.get_ecs())
        ended_ids = []

        for sd in self._slice_dataset:
            sid = int(sd["id"])
            ts = int(sd["ts"])
            ht = int(sd["hts"])
            was_active = (ts <= (t - 1) < ts + ht)
            is_active = (ts <= t < ts + ht)
            if was_active and (not is_active):
                ended_ids.append(sid)

        for sid in ended_ids:
            sd = next(x for x in self._slice_dataset if int(x["id"]) == sid)

            # clear placements
            self._state["X"][sid] = 0
            for f in sd["vnfs"]:
                self._state["y"][(sid, f)] = 0
                for e in range(nECs):
                    self._state["x"][(sid, f, e)] = 0

        return len(ended_ids)

    # forecasting
    def update_forecasts(self, t: int) -> tuple[list[int], list[int]]:
        if self._H - t <= 0:
            return [], []

        rem_horizon = self._H - t

        forecast_embb = [0 for _ in range(rem_horizon)]
        forecast_urllc = [0 for _ in range(rem_horizon)]

        # 1) Perfect forecast from dataset
        for s in self._slice_dataset:
            if s["ts"] < t:
                continue
            if s["ts"] - t >= rem_horizon:
                continue

            if s["type"] == "EMBB":
                forecast_embb[s["ts"] - t] += 1
            else:
                forecast_urllc[s["ts"] - t] += 1

        # 2) Select forecast quality scenario for this control step
        scenario = self._rng.choice(
            ["good", "medium", "bad"],
            p=[0.6, 0.3, 0.1]
        )

        # Initial correctness probability p0 depending on scenario
        if scenario == "good":
            p0 = 0.9
        elif scenario == "medium":
            p0 = 0.7
        else:  # bad
            p0 = 0.5

        # Total linear drop across the horizon
        drop = 0.4

        # 3) Degrade forecast quality along the horizon
        for h in range(rem_horizon):
            if rem_horizon == 1:
                p_correct = p0
            else:
                p_correct = p0 - drop * (h / (rem_horizon - 1))

            # keep probability within [0,1]
            p_correct = float(np.clip(p_correct, 0.0, 1.0))

            # If prediction is wrong, perturb the number of arrivals
            if self._rng.random() > p_correct:
                forecast_embb[h] = self._rng.choice(
                    list(set(range(forecast_embb[h] + 3)).difference({forecast_embb[h]}))
                )

            if self._rng.random() > p_correct:
                forecast_urllc[h] = self._rng.choice(
                    list(set(range(forecast_urllc[h] + 3)).difference({forecast_urllc[h]}))
                )

        return forecast_embb, forecast_urllc

    def get_slice_requests(self, t: int, forecast_embb: list[int], forecast_urllc: list[int]) -> list[Slice]:
        slices: list[Slice] = []

        for s in self._slice_dataset:
            if s["ts"] < t:
                if s["ts"] + s["hts"] - 1 >= t:
                    if s["type"] == "EMBB":
                        slices.append(EMBB(int(s["id"]), s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
                    else:
                        slices.append(URLLC(int(s["id"]), s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
            else:
                #πόσα βήματα μπροστά είναι το start time
                idx = s["ts"] - t
                if idx < 0 or idx >= (self._H - t):
                    continue

                if s["type"] == "EMBB":
                    if forecast_embb[idx] > 0:
                        slices.append(EMBB(int(s["id"]), s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
                        forecast_embb[idx] -= 1
                else:
                    if forecast_urllc[idx] > 0:
                        slices.append(URLLC(int(s["id"]), s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
                        forecast_urllc[idx] -= 1

        # phantom slices
        max_id = int(self._max_id) + 1
        for h in range(self._H - t):
            while forecast_embb[h] > 0:
                F = {f for f in range(5)}
                C = {f: self._rng.choice([2, 4, 8]) for f in range(5)}
                B = {(i, i + 1): 2 for i in range(-1, 4)}
                ht = int(np.clip(np.ceil(self._rng.exponential(scale=self._H / 2)), 1, self._H - t - h))
                slices.append(EMBB(max_id, F, C, B, t + h, ht))
                max_id += 1
                forecast_embb[h] -= 1

            while forecast_urllc[h] > 0:
                F = {f for f in range(4)}
                C = {f: self._rng.choice([2, 4, 8]) for f in range(4)}
                B = {(i, i + 1): 1 for i in range(-1, 3)}
                ht = int(np.clip(np.ceil(self._rng.exponential(scale=self._H / 2)), 1, self._H - t - h))
                slices.append(URLLC(max_id, F, C, B, t + h, ht))
                max_id += 1
                forecast_urllc[h] -= 1

        # for sl in slices:
        #     self._ensure_state_for_slice(sl)

        return slices

    # state update with h=0 decision real slices only
    def update_state(self, solution: dict, slices: list[Slice], t: int) -> None:
        nECs = len(self._oran_arch.get_ecs())
        
        # update ONLY with REAL slices (dataset slices)
        real_slices = [s for s in slices if int(s.get_id()) in self._real_ids]

        for s in real_slices:
            sid = int(s.get_id())            
            self._state["X"][sid] = self._b01(solution["X"].get((sid, 0), 0.0))

            for f in s.get_F():
                self._state["y"][(sid, f)] = self._b01(solution["y"].get((sid, f, 0), 0.0))
                for e in range(nECs):
                    self._state["x"][(sid, f, e)] = self._b01(solution["x"].get((sid, f, e, 0), 0.0))

            # write acceptance only for realized dataset slices
            sd = next((x for x in self._slice_dataset if int(x["id"]) == sid), None)
            if sd is not None and 0 <= t < len(sd["accepted"]):
                sd["accepted"][t] = self._state["X"][sid]


    # metrics at time t (before applying update_state)
    def compute_metrics(
        self,
        solution: dict,
        slices: list[Slice],
        t: int,
        old_x=None,
        old_y=None,
    ) -> dict:
        P_max = float(self._config.get("P_max", 1.0))
        gamma = float(self._config.get("gamma", 0.7))
        P_fix_net = float(self._config.get("P_fix_net", 1.0))
        ksi_erc = float(self._config.get("ksi_erc", 1.0))
        ksi_ee = float(self._config.get("ksi_ee", 1.0))

        nECs = len(self._oran_arch.get_ecs())
        
        w_rev = float(self._config.get("w_rev", 1.0))
        w_power = float(self._config.get("w_power", 1.0 / nECs)) 
        w_reall = float(self._config.get("w_reall", 0.02))

        # metrics only on real slices
        real_slices = [s for s in slices if int(s.get_id()) in self._real_ids]

        admitted = {
        int(s.get_id())
        for s in real_slices
        if s.get_one(t) and self._b01(solution["X"].get((int(s.get_id()), 0), 0.0)) == 1
        }

        u = np.zeros(nECs, dtype=int)
        for e in range(nECs):
            for s in real_slices:
                sid = int(s.get_id())
                if sid in admitted and self._b01(solution["x"].get((sid, 0, e, 0), 0.0)) == 1:
                    u[e] = 1
                    break

        v = np.zeros(nECs, dtype=int)
        if "xy" in solution:
            for e in range(nECs):
                vmax = 0
                for s in real_slices:
                    sid = int(s.get_id())
                    if sid not in admitted:
                        continue
                    for f in sorted(s.get_F())[:-1]:
                        vmax = max(vmax, self._b01(solution["xy"].get((sid, f, e, 0), 0.0)))
                v[e] = vmax

        pc_ec = sum(
            P_max * gamma * u[e]
            + (1.0 - gamma) * (float(self._state["C"][e]) / float(self._oran_arch.get_ecs()[e])) * P_max
            for e in range(nECs)
        )
        pc_fh = sum(
            P_fix_net * u[e] + (float(self._state["B"][e]) / float(fh["bw"]))
            for e, fh in enumerate(self._oran_arch.get_fhs())
        )
        pc_mh = sum(P_fix_net * v[e] for e, _ in enumerate(self._oran_arch.get_mhs()))


        if old_x is None:
            old_x = self._state["x"]
        if old_y is None:
            old_y = self._state["y"]
        #Reallocation abs-diff (active both at t-1 and t), REAL slices only
        reall_cost = 0.0
        if self._reall == 1:
            tmp_y = 0.0
            tmp_x = 0.0
            for s in real_slices:
                sid = int(s.get_id())
                if not (s.get_one(t) and s.get_one(t - 1)):
                    continue
                for f in s.get_F():
                    for e in range(nECs):
                        tmp_y += (float(solution["y"].get((sid, f, 0), 0.0)) * float(old_x.get((sid, f, e), 0.0)) + 
                        float(old_y.get((sid, f), 0.0)) * float(solution["x"].get((sid, f, e, 0), 0.0))) 
                        tmp_x += float(solution["x"].get((sid, f, e, 0), 0.0)) * float(old_x.get((sid, f, e), 0.0))
                        
            reall_cost = 0.5 * (ksi_erc * tmp_y + ksi_ee * tmp_x)

        #Revenue
        rev = sum(
        float(s.get_pr())
        for s in real_slices
        if s.get_one(t) and int(s.get_id()) in admitted
        )
        

        active_realized = sum(
            1 for sd in self._slice_dataset
            if int(sd["ts"]) <= t <= (int(sd["ts"]) + int(sd["hts"]) - 1)
        )

        return {
            "time": t,
            "active-slices": active_realized,
            "accepted-slices": len(admitted),
            "acc-slices": set(admitted),
            "power-consumption": pc_ec + pc_fh + pc_mh,
            "reall-cost": reall_cost,
            "rev": rev,
            "objective": (w_rev * rev) - (w_power * (pc_ec + pc_fh + pc_mh)) - (w_reall * reall_cost),
            "info": solution.get("info", {}),
        }


    def mpc(self) -> None:
        prediction_embb = []
        prediction_urllc = []
        
        # Το d_percentage καθορίζει το μέγεθος του συνόλου W 
        d_percentage = self._config.get("d_percentage", 1.0)
        mode = self._config.get("selection_mode", "heuristic")
        
        outdir = os.path.join(os.getcwd(), f"results/test_{self._test}/{mode}/d_{d_percentage}/n_{self._n_binary}")
        os.makedirs(outdir, exist_ok=True)

        for t in range(self._t0, self._H + self._t0):
            # 1. Καθαρισμός τελειωμένων slices και ενημέρωση πόρων 
            ended = self.release_ended(t)
            self.recompute_CB(t)

            # 2. Πρόβλεψη μελλοντικών αφίξεων (Forecasting) 
            forecast_embb, forecast_urllc = self.update_forecasts(t)
            prediction_embb.append(forecast_embb[0])
            prediction_urllc.append(forecast_urllc[0])

            # 3. Συλλογή όλων των αιτημάτων (τρέχοντα + προβλεπόμενα) 
            slices = self.get_slice_requests(t, forecast_embb, forecast_urllc)
            slices = [s for s in slices if s.get_one(t)]
            if len(slices) > 3:
                slices = slices[:3]  # keep only active slices at t
            # 4. Επιλογή του υποσυνόλου W
            # Αν t=0, βελτιστοποιούμε τα πάντα για σωστό initialization
            # if t == self._t0:
            #     W = {int(s.get_id()) for s in slices}
            # else:
            #     W = self.select_subset_W(slices, d_percentage, t)

            #     # Αν κάποιο slice δεν έχει shifted prediction,
            #     # δεν πρέπει να γίνει fixed εκτός W.
            #     missing_shift = {
            #         int(s.get_id())
            #         for s in slices
            #         if not self.has_shifted_prediction(s)
            #     }

            #     # Τα προσθέτουμε υποχρεωτικά στο W
            #     W = set(W).union(missing_shift)

            # # 5. Προετοιμασία της "μετατοπισμένης" λύσης μόνο για slices που μπορεί να χρειαστούν fixing
            # shifted_now = {
            #     int(s.get_id()): self.build_shifted_now(s)
            #     for s in slices
            #     if int(s.get_id()) not in W
            # }
            time_groups = self.time_groupping(t)
            # 6. Κλήση του μοντέλου με τα ReMPC ορίσματα (W και shifted_now) 
            # _, solution = group_model(
            #     slices, self._oran_arch, self._H, t, 
            #     time_groups, self._state, self._config, 
            #     reall=self._reall,
            #     W=W,
            #     shifted_now=shifted_now,
            # )
            _, solution = model(
                slices, self._oran_arch, self._H, t, self._state, self._config, 
                reall=self._reall,
                n_binary=self._n_binary,
            )

            # 7. Διαχείριση περίπτωσης που δεν βρέθηκε λύση
            if not solution:
                self._mpc_results.append({
                    "time": t,
                    "ended": ended,
                    "active-slices": sum(1 for sd in self._slice_dataset if int(sd["ts"]) <= t <= (int(sd["ts"]) + int(sd["hts"]) - 1)),
                    "accepted-slices": 0,
                    "acc-slices": set(),
                    "power-consumption": None,
                    "reall-cost": None,
                    "rev": None,
                    "objective": None,
                    "info": {"status": "infeasible-or-empty"},
                })
                continue

            # 8. Αποθήκευση της λύσης του h=1 για το επόμενο χρονικό βήμα 
            # self.store_next_prediction(solution, slices, time_groups, t)

            # 9. Ενημέρωση κατάστασης και υπολογισμός μετρικών 
            old_x = dict(self._state["x"])
            old_y = dict(self._state["y"])
            
            self.update_state(solution, slices, t)
            self.recompute_CB(t)

            metrics = self.compute_metrics(solution, slices, t, old_x=old_x, old_y=old_y)
            metrics["ended"] = ended
            self._mpc_results.append(metrics)

        # 10. Αποθήκευση τελικών αποτελεσμάτων σε αρχείο .pkl
        fname = "mpc.pkl" if self._reall == 1 else "mpc_nr.pkl"
        with open(os.path.join(outdir, fname), "wb") as f:
            pickle.dump(self._mpc_results, f)

        # forecast plots 
        real_embb = [0 for _ in range(self._H)]
        real_urllc = [0 for _ in range(self._H)]
        for s in self._slice_dataset:
            if s["type"] == "EMBB":
                real_embb[int(s["ts"])] += 1
            else:
                real_urllc[int(s["ts"])] += 1

        timesteps = np.arange(0, len(real_embb))

        plt.figure(figsize=(12, 5))
        plt.plot(timesteps, real_embb, label="Real", linewidth=2)
        plt.plot(timesteps, prediction_embb, label="Prediction", linestyle="--")
        plt.title("EMBB slice request arrivals per timestep (Real vs Prediction)")
        plt.xlabel("Timestep")
        plt.xticks(timesteps)
        plt.ylabel("Arrivals")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "forecast-embb.png"))

        plt.figure(figsize=(12, 5))
        plt.plot(timesteps, real_urllc, label="Real", linewidth=2)
        plt.plot(timesteps, prediction_urllc, label="Prediction", linestyle="--")
        plt.title("URLLC slice request arrivals per timestep (Real vs Prediction)")
        plt.xlabel("Timestep")
        plt.xticks(timesteps)
        plt.ylabel("Arrivals")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "forecast-urllc.png"))