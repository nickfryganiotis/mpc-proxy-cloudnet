import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.getcwd(), "results")
OUT_DIR = os.path.join(RESULTS_DIR, "plots_comparison_h_vs_r")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_SEEDS = list(range(1, 31))

plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.linewidth"] = 1.5
plt.rcParams["lines.linewidth"] = 2.5

def load_all_modes(results_dir: str) -> pd.DataFrame:
    rows = []
    for root, _, files in os.walk(results_dir):
        if "mpc.pkl" not in files:
            continue

        parts = root.split(os.sep)
        mode_part = [p for p in parts if p in ["heuristic", "random"]]
        seed_part = [p for p in parts if p.startswith("test_")]
        d_part = [p for p in parts if p.startswith("d_")]
        n_part = [p for p in parts if p.startswith("n_")]

        if not seed_part or not d_part or not n_part or not mode_part:
            continue

        seed = int(seed_part[0].split("_")[1])
        if seed not in TARGET_SEEDS:
            continue

        mode = mode_part[0]
        d_val = float(d_part[0].split("_")[1])
        n_binary = int(n_part[0].split("_")[1])

        with open(os.path.join(root, "mpc.pkl"), "rb") as f:
            res = pickle.load(f)

        df = pd.DataFrame(res)
        
        if "info" in df:
            runtimes = [float(item.get("runtime", 0.0)) for item in df["info"] if isinstance(item, dict)]
            total_runtime = float(np.sum(runtimes))
        else:
            total_runtime = 0.0

        total_obj = df["objective"].fillna(0.0).sum() if "objective" in df else 0.0
        
        if "accepted-slices" in df and "active-slices" in df:
            acc_sum = df["accepted-slices"].sum()
            act_sum = df["active-slices"].sum()
            acc_ratio = (acc_sum / act_sum) if act_sum > 0 else 0.0
        else:
            acc_ratio = 0.0

        rows.append({
            "Seed": seed,
            "Mode": mode,
            "D_Percentage": d_val,
            "N_Binary": n_binary,
            "Objective": float(total_obj),
            "Runtime": float(total_runtime),
            "Acceptance": float(acc_ratio)
        })

    return pd.DataFrame(rows)

def add_normalization(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    base_rows = []
    for seed in out["Seed"].unique():
        sub = out[(out["Seed"] == seed) & (out["Mode"] == "heuristic") & (out["D_Percentage"] == 1.0)].sort_values("N_Binary")
        if not sub.empty:
            base_obj = sub.iloc[-1]["Objective"]
            base_rows.append((seed, base_obj))
    
    base_df = pd.DataFrame(base_rows, columns=["Seed", "Base_Obj"])
    out = out.merge(base_df, on="Seed", how="left")
    out["Norm_Objective"] = 100.0 * out["Objective"] / out["Base_Obj"]
    return out

def plot_comparison(df: pd.DataFrame):
    # Προσθέτουμε και το 1.0 στη λίστα των d που θέλουμε να σχεδιάσουμε
    d_vals = [0.5, 0.8, 1.0]
    metrics = [
        ("Norm_Objective", "Objective (%)", False), 
        ("Acceptance", "Acceptance Ratio", False),
        ("Runtime", "Total Runtime (sec)", True) 
    ]

    for metric_col, ylabel, use_log in metrics:
        plt.figure(figsize=(10, 6))
        
        for d in d_vals:
            for mode in ["heuristic", "random"]:
                # Για d=1.0 σχεδιάζουμε μόνο μία φορά (heuristic) και το λέμε Full MPC
                if d == 1.0:
                    if mode == "random": continue
                    label_name = "Full MPC"
                    color = "black"
                    linestyle = "-"
                    marker = "D"
                else:
                    label_name = f"{mode.capitalize()} (d={d})"
                    linestyle = "-" if mode == "heuristic" else "--"
                    marker = "o" if mode == "heuristic" else "x"
                    if mode == "heuristic":
                        color = "tab:blue" if d == 0.5 else "tab:cyan"
                    else:
                        color = "tab:red" if d == 0.5 else "tab:orange"

                sub = df[(df["D_Percentage"] == d) & (df["Mode"] == mode)]
                if sub.empty: continue
                
                res = sub.groupby("N_Binary")[metric_col].mean().sort_index()
                
                plt.plot(res.index, res.values, label=label_name, 
                         linestyle=linestyle, marker=marker, color=color, linewidth=2.5 if d==1.0 else 2.0)

        plt.title(f"Heuristic vs Random vs Full MPC: {metric_col}")
        plt.xlabel("N_binary")
        plt.ylabel(ylabel)
        if use_log:
            plt.yscale("log")
        
        plt.xticks([1, 2, 3, 4, 8])
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"Comparison_{metric_col}.png"))
        plt.close()

def main():
    df = load_all_modes(RESULTS_DIR)
    if df.empty:
        print("No data found for comparison!")
        return
    df = add_normalization(df)
    
    summary = df.groupby(["Mode", "D_Percentage", "N_Binary"])[["Norm_Objective", "Runtime", "Acceptance"]].mean()
    summary.to_csv(os.path.join(OUT_DIR, "comparison_summary.csv"))
    print(summary)
    
    plot_comparison(df)
    print(f"Comparison plots (including Full MPC) saved in {OUT_DIR}")

if __name__ == "__main__":
    main()