import pickle
import os
import numpy as np
from slice import Slice, EMBB, URLLC

def generate_testing_dataset(H: int, seed: int, rng: np.random.Generator):
    # Creating test dataset
        hours = H
        lambda_embb = 0.7# avg eMBB requests per hour
        lambda_urllc = 0.7# avg URLLC requests per hour
        # Simulate slice requests using Poisson distribution
        embb_requests = rng.poisson(lambda_embb, size=hours)
        urllc_requests = rng.poisson(lambda_urllc, size=hours)
        slices = []
        s_id = 0
        for i in range(hours):
            for _ in range(embb_requests[i]):
                F = {f for f in range(5)}
                C = {f: rng.choice([2, 4, 8]) for f in range(5)}
                B = {(j, j+1): 2 for j in range(-1, 4)}
                t = i
                ht = int(np.clip(np.ceil(rng.exponential(scale=hours/2)), 1, hours - t))
                slices.append(EMBB(s_id, F, C, B, t, ht))
                s_id += 1
            for _ in range(urllc_requests[i]):
                F = {f for f in range(4)}
                C = {f: rng.choice([2, 4, 8]) for f in range(4)}
                B = {(j, j+1): 1 for j in range(-1, 3)}
                t = i
                ht = int(np.clip(np.ceil(rng.exponential(scale=hours/2)), 1, hours - t))
                slices.append(URLLC(s_id, F, C, B, i, ht))
                s_id += 1
        dataset_path = os.path.join(os.getcwd(),f"datasets/test_{seed}.pkl")
        if not os.path.isfile(dataset_path):
            slices_dataset = [
                {   
                    "id": s.get_id(),
                    "type": type(s).__name__,
                    "vnfs": s.get_F(),
                    "cpu": s.get_C(),
                    "bw": s.get_B(),
                    "ts": s.get_t(),
                    "hts": s.get_ht(),
                    "prs": s.get_pr() 
                }   for s in slices
            ]
            with open(dataset_path, "wb") as f:
                pickle.dump(slices_dataset, f)
        return slices