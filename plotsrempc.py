import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.getcwd(), "results")
OUT_DIR = os.path.join(RESULTS_DIR, "plots_rempc_heuristic")
os.makedirs(OUT_DIR, exist_ok=True)

# TARGET_SEEDS = set(range(1, 24))
# TARGET_SEEDS.remove(4)
# TARGET_SEEDS = list(TARGET_SEEDS)
# HIGHLIGHT_N = 2
TARGET_SEEDS = [10, 11, 13, 14, 15, 18]

plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.linewidth"] = 1.5
plt.rcParams["lines.linewidth"] = 2.5


def load_heuristic_runs(results_dir: str) -> pd.DataFrame:
    rows = []
    for root, _, files in os.walk(results_dir):
        if "mpc.pkl" not in files:
            continue

        parts = root.split(os.sep)
        if "heuristic-binary" not in parts:
            continue

        seed_part = [p for p in parts if p.startswith("test_")]
        d_part = [p for p in parts if p.startswith("d_")]
        L_part = [p for p in parts if p.startswith("L_")]

        if not seed_part or not d_part or not L_part:
            continue

        seed = int(seed_part[0].split("_")[1])
        if seed not in TARGET_SEEDS:
            continue

        d_val = float(d_part[0].split("_")[1])
        L_val = int(L_part[0].split("_")[1])

        with open(os.path.join(root, "mpc.pkl"), "rb") as f:
            res = pickle.load(f)

        df = pd.DataFrame(res)

        # --- Objective Calculations ---
        if "objective" in df and not df["objective"].empty:
            obj_series = df["objective"].fillna(0.0)
            total_obj = obj_series.sum()
            first_obj = float(obj_series.iloc[0])
            remaining_obj = float(obj_series.iloc[1:].sum())
        else:
            total_obj = 0.0
            first_obj = 0.0
            remaining_obj = 0.0

        # --- Runtime Calculations ---
        if "info" in df and not df["info"].empty:
            runtimes = [float(item.get("runtime", 0.0)) for item in df["info"] if isinstance(item, dict)]
            total_runtime = float(np.sum(runtimes))
            first_runtime = float(runtimes[0]) if runtimes else 0.0
            remaining_runtime = float(np.sum(runtimes[1:])) if len(runtimes) > 1 else 0.0
        else:
            total_runtime = 0.0
            first_runtime = 0.0
            remaining_runtime = 0.0

        # --- Other Metrics ---
        total_power = df["power-consumption"].fillna(0.0).sum() if "power-consumption" in df else 0.0
        total_reall = df["reall-cost"].fillna(0.0).sum() if "reall-cost" in df else 0.0

        if "accepted-slices" in df and "active-slices" in df:
            acc_sum = df["accepted-slices"].sum()
            act_sum = df["active-slices"].sum()
            acc_ratio = (acc_sum / act_sum) if act_sum > 0 else 0.0
        else:
            acc_ratio = 0.0

        rows.append({
            "Seed": seed,
            "D_Percentage": d_val,
            "N_Binary": 8,
            "L_Val": L_val,          # <-- now tracked
            "Objective": float(total_obj),
            "Objective_First": first_obj,
            "Objective_Remaining": remaining_obj,
            "Runtime": float(total_runtime),
            "Runtime_First": first_runtime,
            "Runtime_Remaining": remaining_runtime,
            "Power": float(total_power),
            "Reallocation": float(total_reall),
            "Acceptance": float(acc_ratio)
        })

    return pd.DataFrame(rows)


def add_normalization(df: pd.DataFrame, results_dir: str) -> pd.DataFrame:
    """Normalize objective per seed relative to results/test_i/heuristic/d_1.0/n_8."""
    out = df.copy()
    base_rows = []

    for seed in out["Seed"].unique():
        baseline_path = os.path.join(results_dir, f"test_{seed}", "heuristic", "d_1.0", "n_8", "mpc.pkl")
        if not os.path.exists(baseline_path):
            continue

        with open(baseline_path, "rb") as f:
            res = pickle.load(f)

        base_df = pd.DataFrame(res)
        base_obj = base_df["objective"].fillna(0.0).sum() if "objective" in base_df else 0.0
        if base_obj == 0.0:
            continue

        base_rows.append({"Seed": seed, "Base_Obj": float(base_obj)})

    base_df = pd.DataFrame(base_rows)
    out = out.merge(base_df, on="Seed", how="left")
    out["Norm_Objective"] = 100.0 * out["Objective"] / out["Base_Obj"]
    out["Norm_Objective"] = out["Norm_Objective"].fillna(0.0)
    return out


# ---------------------------------------------------------------------------
# Colour / marker helpers so each L gets a consistent style across all plots
# ---------------------------------------------------------------------------
_MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
_COLORS  = plt.rcParams['axes.prop_cycle'].by_key()['color']

def _style(L_vals):
    """Return {L: (color, marker)} for the sorted list of L values."""
    return {
        L: (_COLORS[i % len(_COLORS)], _MARKERS[i % len(_MARKERS)])
        for i, L in enumerate(sorted(L_vals))
    }


def plot_heuristic_analysis(df: pd.DataFrame):
    d_vals = sorted(df["D_Percentage"].unique())
    L_vals = sorted(df["L_Val"].unique())
    styles = _style(L_vals)

    # ------------------------------------------------------------------
    # Helper: one figure with one line per (L, d) combination.
    # Pass group_by="L" to get one line per L (d shown via linestyle),
    # or group_by="d" for one line per d (L shown via linestyle) —
    # here we use group_by="L" throughout for a clean legend.
    # ------------------------------------------------------------------

    # 1. Normalised Objective vs d  (x = D_Percentage, one line per L)
    plt.figure(figsize=(9, 6))
    for L in L_vals:
        color, marker = styles[L]
        sub = df[df["L_Val"] == L].groupby("D_Percentage")["Norm_Objective"].agg(["mean", "std"])
        plt.plot(sub.index, sub["mean"], marker=marker, color=color, label=f"L={L}")
        plt.fill_between(sub.index, sub["mean"] - sub["std"], sub["mean"] + sub["std"], alpha=0.12, color=color)
    plt.title("Normalized Objective vs D Percentage")
    plt.xlabel("D Percentage")
    plt.ylabel("Objective (%)")
    plt.legend(title="L value")
    plt.grid(True, ls="--")
    plt.savefig(os.path.join(OUT_DIR, "1_Objective_vs_D.png"))
    plt.close()

    # 2. Runtime vs d  (log scale)
    plt.figure(figsize=(9, 6))
    for L in L_vals:
        color, marker = styles[L]
        sub = df[df["L_Val"] == L].groupby("D_Percentage")["Runtime"].mean()
        plt.plot(sub.index, sub.values, marker=marker, color=color, label=f"L={L}")
    plt.yscale("log")
    plt.title("Execution Time vs D Percentage (Log Scale)")
    plt.xlabel("D Percentage")
    plt.ylabel("Total Runtime (sec)")
    plt.legend(title="L value")
    plt.grid(True, which="both", ls="--")
    plt.savefig(os.path.join(OUT_DIR, "2_Runtime_vs_D.png"))
    plt.close()

    # 3. Acceptance Ratio vs d
    plt.figure(figsize=(9, 6))
    for L in L_vals:
        color, marker = styles[L]
        sub = df[df["L_Val"] == L].groupby("D_Percentage")["Acceptance"].mean()
        plt.plot(sub.index, sub.values, marker=marker, color=color, label=f"L={L}")
    plt.title("Acceptance Ratio vs D Percentage")
    plt.xlabel("D Percentage")
    plt.ylabel("Ratio")
    plt.ylim(0, 1)
    plt.legend(title="L value")
    plt.grid(True, ls="--")
    plt.savefig(os.path.join(OUT_DIR, "3_Acceptance_vs_D.png"))
    plt.close()

    # 4. Trade-off: Objective vs Runtime  (each point = one (L, d) combo)
    plt.figure(figsize=(10, 7))
    for L in L_vals:
        color, marker = styles[L]
        sub = df[df["L_Val"] == L].groupby("D_Percentage")[["Runtime", "Norm_Objective"]].mean()
        plt.scatter(sub["Runtime"], sub["Norm_Objective"], s=120, color=color, marker=marker, label=f"L={L}", zorder=3)
        for d in sub.index:
            plt.text(sub.loc[d, "Runtime"] * 1.05, sub.loc[d, "Norm_Objective"], f"d={d}", fontsize=8)
    plt.xscale("log")
    plt.title("Benefit (Objective) vs Cost (Runtime)")
    plt.xlabel("Runtime (sec) — Log Scale")
    plt.ylabel("Objective (%)")
    plt.legend(title="L value")
    plt.grid(True, which="both", ls="--")
    plt.savefig(os.path.join(OUT_DIR, "4_Tradeoff_Heuristic.png"))
    plt.close()

    # 5. Power Consumption vs d
    plt.figure(figsize=(9, 6))
    for L in L_vals:
        color, marker = styles[L]
        sub = df[df["L_Val"] == L].groupby("D_Percentage")["Power"].mean()
        plt.plot(sub.index, sub.values, marker=marker, color=color, label=f"L={L}")
    plt.title("Total Power Consumption vs D Percentage")
    plt.xlabel("D Percentage")
    plt.ylabel("Power Units")
    plt.legend(title="L value")
    plt.grid(True, ls="--")
    plt.savefig(os.path.join(OUT_DIR, "5_Power_vs_D.png"))
    plt.close()

    # 6. Reallocation Cost vs d
    plt.figure(figsize=(9, 6))
    for L in L_vals:
        color, marker = styles[L]
        sub = df[df["L_Val"] == L].groupby("D_Percentage")["Reallocation"].mean()
        plt.plot(sub.index, sub.values, marker=marker, color=color, label=f"L={L}")
    plt.title("Total Reallocation Cost vs D Percentage")
    plt.xlabel("D Percentage")
    plt.ylabel("Cost Units")
    plt.legend(title="L value")
    plt.grid(True, ls="--")
    plt.savefig(os.path.join(OUT_DIR, "6_Reallocation_vs_D.png"))
    plt.close()


def calculate_and_plot_custom_metrics(df: pd.DataFrame):
    """
    Split-horizon combinations: first step from N=1,d=1.0 baseline,
    remaining steps from N=2 at d in [0.5, 0.8, 1.0].
    Now broken out per L value.
    """
    target_d_vals = [0.5, 0.8, 1.0]
    L_vals = sorted(df["L_Val"].unique())
    styles = _style(L_vals)

    # Collect per-seed results keyed by (L, d)
    obj_by_Ld        = {(L, d): [] for L in L_vals for d in target_d_vals}
    rt_first_by_Ld   = {(L, d): [] for L in L_vals for d in target_d_vals}
    rt_rem_by_Ld     = {(L, d): [] for L in L_vals for d in target_d_vals}

    for seed in df["Seed"].unique():
        seed_df = df[df["Seed"] == seed]

        for L in L_vals:
            L_df = seed_df[seed_df["L_Val"] == L]

            # Baseline: N=1, d=1.0 for this L
            base = L_df[(L_df["N_Binary"] == 1) & (L_df["D_Percentage"] == 1.0)]
            if base.empty:
                continue

            first_obj_n1 = base.iloc[0]["Objective_First"]
            first_rt_n1  = base.iloc[0]["Runtime_First"]

            highest_total_obj = L_df["Objective"].max()
            if highest_total_obj == 0:
                highest_total_obj = 1.0

            for d in target_d_vals:
                target = L_df[(L_df["N_Binary"] == 2) & (L_df["D_Percentage"] == d)]
                if target.empty:
                    continue

                rem_obj_n2 = target.iloc[0]["Objective_Remaining"]
                rem_rt_n2  = target.iloc[0]["Runtime_Remaining"]

                obj_by_Ld[(L, d)].append((first_obj_n1 + rem_obj_n2) / highest_total_obj)
                rt_first_by_Ld[(L, d)].append(first_rt_n1)
                rt_rem_by_Ld[(L, d)].append(rem_rt_n2)

    # --- Plot 7: Custom Combined Objective Ratio, grouped bar per L ---
    x_indexes = np.arange(len(target_d_vals))
    bar_width = 0.8 / max(len(L_vals), 1)
    offsets = np.linspace(-(len(L_vals) - 1) / 2, (len(L_vals) - 1) / 2, len(L_vals)) * bar_width

    plt.figure(figsize=(9, 6))
    for i, L in enumerate(L_vals):
        color, _ = styles[L]
        means = [
            np.mean(obj_by_Ld[(L, d)]) * 100.0 if obj_by_Ld[(L, d)] else 0.0
            for d in target_d_vals
        ]
        bars = plt.bar(x_indexes + offsets[i], means, width=bar_width,
                       label=f"L={L}", color=color, alpha=0.85, edgecolor='black')
        for bar, val in zip(bars, means):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{val:.1f}%", ha='center', fontsize=7, fontweight='bold')

    plt.title("Custom Combined Objective Ratio (Avg Across Tests)")
    plt.xticks(x_indexes, [f"d={d}" for d in target_d_vals])
    plt.xlabel("Configuration (with N=1, d=1.0 First Objective)")
    plt.ylabel("Ratio of Max Objective (%)")
    plt.ylim(0, 115)
    plt.legend(title="L value")
    plt.grid(True, axis='y', ls="--")
    plt.savefig(os.path.join(OUT_DIR, "7_Custom_Objective_Combination.png"))
    plt.close()

    # --- Plot 8: Stacked Runtime Breakdown, one subplot per L ---
    n_L = len(L_vals)
    fig, axes = plt.subplots(1, n_L, figsize=(5 * n_L, 5), sharey=True)
    if n_L == 1:
        axes = [axes]

    for ax, L in zip(axes, L_vals):
        color, _ = styles[L]
        avg_first = [np.mean(rt_first_by_Ld[(L, d)]) if rt_first_by_Ld[(L, d)] else 0.0 for d in target_d_vals]
        avg_rem   = [np.mean(rt_rem_by_Ld[(L, d)])   if rt_rem_by_Ld[(L, d)]   else 0.0 for d in target_d_vals]

        ax.bar(x_indexes, avg_first, label="First (N=1, d=1.0)", color='#4f81bd', edgecolor='black', width=0.5)
        ax.bar(x_indexes, avg_rem, bottom=avg_first, label="Remaining (N=2)", color='#c0504d', edgecolor='black', width=0.5)
        ax.set_title(f"L={L}")
        ax.set_xticks(x_indexes)
        ax.set_xticklabels([f"d={d}" for d in target_d_vals])
        ax.set_xlabel("D Percentage")
        ax.grid(True, axis='y', ls="--")
        if ax is axes[0]:
            ax.set_ylabel("Execution Time (sec)")
            ax.legend(fontsize=8)

    fig.suptitle("Execution Time Breakdown (Avg Across Tests) by L", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "8_Custom_Runtime_Combination.png"), bbox_inches="tight")
    plt.close()


def main():
    df = load_heuristic_runs(RESULTS_DIR)
    if df.empty:
        print("No heuristic data found!")
        return
    df = add_normalization(df, RESULTS_DIR)

    summary = (
        df.groupby(["L_Val", "D_Percentage", "N_Binary"])
          [["Norm_Objective", "Runtime", "Acceptance", "Power", "Reallocation"]]
          .mean()
    )
    summary.to_csv(os.path.join(OUT_DIR, "heuristic_summary.csv"))
    print(summary)

    plot_heuristic_analysis(df)
    calculate_and_plot_custom_metrics(df)
    print(f"All plots saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
