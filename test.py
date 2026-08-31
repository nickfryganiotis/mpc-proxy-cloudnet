# import pandas as pd
# import os
# import pickle

# for i in range(1, 19):
#     with open(os.path.join("results", f"test_{i}", "heuristic", "d_1.0", "n_8", "mpc.pkl"), "rb") as f:
#         data = pickle.load(f)
#     df = pd.DataFrame(data)
#     if not df[df["objective"] < 0.0].empty:
#         print(i)
    
import pandas as pd
import os
import pickle

l = list(range(1, 4)) + list(range(5, 19))

for i in l:
    with open(os.path.join("results", f"test_{i}", "heuristic", "d_1.0", "n_8", "mpc.pkl"), "rb") as f:
        data = pickle.load(f)
    df = pd.DataFrame(data)
    optimal_obj = df["objective"].sum()
    for L in [3, 4, 5]:
        for d in [0.5, 0.8, 1.0]:
            with open(os.path.join("results", f"test_{i}", "heuristic-binary", f"L_{L}", f"d_{d}", "mpc.pkl"), "rb") as f:
                data = pickle.load(f)
            df = pd.DataFrame(data)
            suboptimal_obj = df["objective"].sum()
            if suboptimal_obj > optimal_obj:
                print(i, L, d)


    # if not df[df["objective"] < 0.0].empty:
    #     print(i)
    