import os
import numpy as np
from oran import Oran
from generate_dataset import generate_testing_dataset
# from mpc_2 import MPC
from mpc_n import MPC

def main():
    H = 8
    t0 = 0
    reall = 1
    # modify n_binary_list
    # n-binary -> {1, 2, 4, 8}
    # groups -> {8}                    
    n_binary_list = [1, 2, 4, 8]
    # modify d_list
    # n-binary -> {1.0}
    # groups -> {0.5, 0.8, 1.0}
    d_list = [1.0]  
    # seeds = [6] + list(range(9, 13))
    # seeds = list(range(6, 13))
    seeds = list(range(1, 19))
    # modify L_list
    # n-binary -> {8}
    # groups -> {3, 4, 5}
    L_list = [8]
    
    base_dir = os.getcwd()
    datasets_dir = os.path.join(base_dir, "datasets")
    os.makedirs(datasets_dir, exist_ok=True)

    # O-RAN architecture
    nECs = 5
    ECs = [16 for _ in range(nECs)]
    RC = 64
    FHs = [{"bw": 20, "del": 4} for _ in range(nECs)]
    MHs = [{"bw": 40, "del": 8} for _ in range(nECs)]
    oran_arch = Oran(ECs, RC, FHs, MHs)

    # Configuration
    config = {
        "P_max": 1.0,
        "gamma": 0.8,
        "P_fix_net": 0.8,
        "ksi_erc": 3,
        "ksi_ee": 1,
        "w_rev": 0.5,
        "w_power": 0.2,
        "w_reall": 0.02,
        "MIPGap": 0.01,
        "OutputFlag": 1,
        "selection_mode": "heuristic", 
    }
    for L in L_list:
        for seed in seeds:
            print(f"\n====================")
            print(f"[INFO] TEST seed={seed}")
            print(f"====================")

            rng = np.random.default_rng(np.random.MT19937(seed=seed))
            dataset_path = os.path.join(datasets_dir, f"test_{seed}.pkl")

            if not os.path.isfile(dataset_path):
                print(f"[INFO] Generating dataset: {dataset_path}")
                generate_testing_dataset(H, seed, rng)

            for d_val in d_list:
                config["d_percentage"] = d_val  
                
                for n_binary in n_binary_list:
                    print(f"[INFO] Run ReMPC: seed={seed}, d={d_val}, n_binary={n_binary}")
                    
                    # mpc_obj = MPC(
                    #     seed=seed + 1,
                    #     t0=t0,
                    #     H=H,
                    #     oran_arch=oran_arch,
                    #     test=seed,
                    #     config=config,
                    #     reall=reall,
                    #     n_binary=n_binary,
                    #     L=L
                    # )
                    mpc_obj = MPC(
                        seed=seed + 1,
                        t0=t0,
                        H=H,
                        oran_arch=oran_arch,
                        test=seed,
                        config=config,
                        reall=reall,
                        n_binary=n_binary,
                    )
                    mpc_obj.mpc()

    print("\n[INFO] ALL ReMPC RUNS DONE.")

if __name__ == "__main__":
    main()