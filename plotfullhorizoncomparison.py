import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.getcwd(), "results")
OUT_DIR = os.path.join(RESULTS_DIR, "plots_final_comparison_n8")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_SEEDS = list(range(1, 31))

def load_n8_data(results_dir: str) -> pd.DataFrame:
    rows = []
    for root, _, files in os.walk(results_dir):
        if "mpc.pkl" not in files: continue
        parts = root.split(os.sep)
        
        if not any(p == "n_8" for p in parts): continue
        
        mode_part = [p for p in parts if p in ["heuristic", "random"]]
        seed_part = [p for p in parts if p.startswith("test_")]
        d_part = [p for p in parts if p.startswith("d_")]
        
        if not all([mode_part, seed_part, d_part]): continue
        
        seed = int(seed_part[0].split("_")[1])
        if seed not in TARGET_SEEDS: continue
        
        with open(os.path.join(root, "mpc.pkl"), "rb") as f:
            res = pickle.load(f)
        df_temp = pd.DataFrame(res)
        
        total_obj = df_temp["objective"].sum()
        
        if "info" in df_temp:
            total_runtime = sum(float(item.get("runtime", 0.0)) for item in df_temp["info"] if isinstance(item, dict))
        else:
            total_runtime = 0.0
            
        rows.append({
            "Seed": seed,
            "Mode": mode_part[0],
            "D_Percentage": float(d_part[0].split("_")[1]),
            "Objective": total_obj,
            "Runtime": total_runtime
        })
    return pd.DataFrame(rows)

def plot_combined_n8(df: pd.DataFrame):
    # 1. Κανονικοποίηση για το Objective
    base = df[(df["Mode"] == "heuristic") & (df["D_Percentage"] == 1.0)].groupby("Seed")["Objective"].first()
    df = df.merge(base.rename("Base"), on="Seed")
    df["Norm_Obj"] = 100 * df["Objective"] / df["Base"]
    
    # Υπολογισμός μέσων όρων
    summary_obj = df.groupby(["D_Percentage", "Mode"])["Norm_Obj"].mean().unstack()
    summary_time = df.groupby(["D_Percentage", "Mode"])["Runtime"].mean().unstack()

    # --- Plot 1: Objective ---
    ax1 = summary_obj.plot(kind='bar', figsize=(10, 6), color=['#1f77b4', '#d62728'], edgecolor='black', zorder=3)
    plt.title("Performance Comparison at Full Horizon (N=8)")
    plt.ylabel("Normalized Objective (%)")
    plt.xlabel("Selection Percentage (d)")
    plt.ylim(0, 115)
    plt.grid(axis='y', ls='--', alpha=0.7, zorder=0)
    plt.legend(title="Selection Mode")
    plt.xticks(rotation=0)
    for p in ax1.patches:
        ax1.annotate(f"{p.get_height():.1f}%", (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 9), textcoords='offset points', weight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "N8_Comparison_Objective.png"))
    plt.close()

    # --- Plot 2: Runtime ---
    ax2 = summary_time.plot(kind='bar', figsize=(10, 6), color=['#1f77b4', '#d62728'], edgecolor='black', zorder=3)
    plt.title("Runtime Comparison at Full Horizon (N=8)")
    plt.ylabel("Total Execution Time (seconds)")
    plt.xlabel("Selection Percentage (d)")
    plt.grid(axis='y', ls='--', alpha=0.7, zorder=0)
    plt.legend(title="Selection Mode")
    plt.xticks(rotation=0)
    for p in ax2.patches:
        height = p.get_height()
        if height > 0:
            ax2.annotate(f"{height:.1f}s", (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='center', xytext=(0, 9), textcoords='offset points', weight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "N8_Comparison_Runtime.png"))
    plt.close()

if __name__ == "__main__":
    data = load_n8_data(RESULTS_DIR)
    if not data.empty:
        plot_combined_n8(data)
        print(f"Both N=8 plots (Objective & Runtime) saved in {OUT_DIR}")