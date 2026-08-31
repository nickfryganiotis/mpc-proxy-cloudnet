import os
import pickle
import numpy as np
import pandas as pd

RESULTS_DIR = os.path.join(os.getcwd(), "results")
TARGET_SEEDS = list(range(1, 19))

def load_heuristic_runs(results_dir: str) -> pd.DataFrame:
    rows = []
    for root, _, files in os.walk(results_dir):
        if "mpc.pkl" not in files:
            continue

        parts = root.split(os.sep)
        if "heuristic" not in parts:
            continue

        seed_part = [p for p in parts if p.startswith("test_")]
        d_part = [p for p in parts if p.startswith("d_")]
        n_part = [p for p in parts if p.startswith("n_")]

        if not seed_part or not d_part or not n_part:
            continue

        seed = int(seed_part[0].split("_")[1])
        if seed not in TARGET_SEEDS:
            continue

        try:
            d_val = float(d_part[0].split("_")[1])
            n_binary = int(n_part[0].split("_")[1])
        except ValueError:
            continue

        with open(os.path.join(root, "mpc.pkl"), "rb") as f:
            res = pickle.load(f)

        df = pd.DataFrame(res)

        if len(df) > 0:
            df = df.iloc[0:1]
        else:
            continue

        total_obj = df["objective"].fillna(0.0).sum() if "objective" in df else 0.0
        total_power = df["power-consumption"].fillna(0.0).sum() if "power-consumption" in df else 0.0
        total_reall = df["reall-cost"].fillna(0.0).sum() if "reall-cost" in df else 0.0
        
        if "info" in df:
            runtimes = [float(item.get("runtime", 0.0)) for item in df["info"] if isinstance(item, dict)]
            total_runtime = float(np.sum(runtimes))
        else:
            total_runtime = 0.0

        if "accepted-slices" in df and "active-slices" in df:
            acc_sum = df["accepted-slices"].sum()
            act_sum = df["active-slices"].sum()
            acc_ratio = (acc_sum / act_sum) if act_sum > 0 else 0.0
        else:
            acc_ratio = 0.0

        rows.append({
            "Seed": seed,
            "D_Percentage": d_val,
            "N_Binary": n_binary,
            "Objective": float(total_obj),
            "Runtime": float(total_runtime),
            "Power": float(total_power),
            "Reallocation": float(total_reall),
            "Acceptance": float(acc_ratio)
        })

    return pd.DataFrame(rows)

def add_normalization(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    base_rows = []
    for seed in out["Seed"].unique():
        sub = out[(out["Seed"] == seed) & (out["D_Percentage"].isin([1.0, 1]))].sort_values("N_Binary")
        if not sub.empty:
            base_obj = sub.iloc[-1]["Objective"]
        else:
            base_obj = out[out["Seed"] == seed]["Objective"].max()
        base_rows.append((seed, base_obj))
    
    base_df = pd.DataFrame(base_rows, columns=["Seed", "Base_Obj"])
    out = out.merge(base_df, on="Seed", how="left")
    out["Norm_Objective"] = 100.0 * (out["Objective"] / out["Base_Obj"])
    return out

def main():
    df = load_heuristic_runs(RESULTS_DIR)
    if df.empty:
        return
    
    df = add_normalization(df)
    
    summary = df.groupby(["D_Percentage", "N_Binary"])[
        ["Norm_Objective", "Runtime", "Power", "Reallocation", "Acceptance"]
    ].mean()
    
    pd.set_option('display.max_rows', None)
    pd.set_option('display.float_format', lambda x: '%.6f' % x)
    
    print(summary.to_string(header=False))

if __name__ == "__main__":
    main()