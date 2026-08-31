import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.getcwd(), "results")
OUT_DIR = os.path.join(RESULTS_DIR, "plots_n_binary_only")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_SEEDS = list(range(1, 31))
HIGHLIGHT_N = 2

plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.linewidth"] = 1.5
plt.rcParams["lines.linewidth"] = 2.5


def load_all_runs(results_dir: str) -> pd.DataFrame:
    """
    Διαβάζει results/test_<seed>/heuristic/d_1.0/n_<N>/mpc.pkl
    """
    rows = []

    for root, _, files in os.walk(results_dir):
        if "mpc.pkl" not in files:
            continue

        parts = root.split(os.sep)
        
        if "heuristic" not in parts or "d_1.0" not in parts:
            continue

        seed_part = [p for p in parts if p.startswith("test_")]
        n_part = [p for p in parts if p.startswith("n_")]
        
        if not seed_part or not n_part:
            continue

        seed = int(seed_part[0].split("_")[1])
        
        if seed not in TARGET_SEEDS:
            continue

        n_binary = int(n_part[0].split("_")[1])

        with open(os.path.join(root, "mpc.pkl"), "rb") as f:
            res = pickle.load(f)

        df = pd.DataFrame(res)

        total_obj = df["objective"].fillna(0.0).sum() if "objective" in df else 0.0
        total_power = df["power-consumption"].fillna(0.0).sum() if "power-consumption" in df else 0.0
        total_reall = df["reall-cost"].fillna(0.0).sum() if "reall-cost" in df else 0.0

        if "info" in df:
            runtimes = []
            for item in df["info"]:
                if isinstance(item, dict):
                    runtimes.append(float(item.get("runtime", 0.0)))
                else:
                    runtimes.append(0.0)
            total_runtime = float(np.sum(runtimes))
        else:
            total_runtime = 0.0

        if "accepted-slices" in df and "active-slices" in df:
            acc_sum = df["accepted-slices"].fillna(0.0).sum()
            act_sum = df["active-slices"].fillna(0.0).sum()
            acceptance_ratio = (acc_sum / act_sum) if act_sum > 0 else np.nan
        else:
            acceptance_ratio = np.nan

        rows.append({
            "Seed": seed,
            "N_Binary": n_binary,
            "Objective": float(total_obj),
            "Total Runtime": float(total_runtime),
            "Total Power": float(total_power),
            "Total Reallocation": float(total_reall),
            "Acceptance Ratio": float(acceptance_ratio),
        })

    out = pd.DataFrame(rows).sort_values(["Seed", "N_Binary"]).reset_index(drop=True)
    return out


def add_normalized_objective(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    base_rows = []
    for seed in sorted(out["Seed"].unique()):
        sub = out[out["Seed"] == seed].sort_values("N_Binary")
        base_obj = float(sub.iloc[-1]["Objective"])
        base_rows.append((seed, base_obj))

    base = pd.DataFrame(base_rows, columns=["Seed", "Base_Obj"])
    out = out.merge(base, on="Seed", how="left")
    out["Norm_Objective"] = 100.0 * out["Objective"] / out["Base_Obj"].replace({0: np.nan})
    return out


def mean_std_by_n(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby("N_Binary")[col]
    st = pd.DataFrame({
        "N_Binary": g.mean().index.values,
        "mean": g.mean().values,
        "std": g.std(ddof=1).fillna(0.0).values,
    }).sort_values("N_Binary")
    return st


def plot_line_with_band(st: pd.DataFrame, title: str, ylabel: str, out_name: str,
                        logy: bool = False, hline: float | None = None, ylim: tuple | None = None):
    x = st["N_Binary"].values
    y = st["mean"].values
    s = st["std"].values

    plt.figure(figsize=(8.5, 6))
    plt.plot(x, y, marker="o")
    plt.fill_between(x, y - s, y + s, alpha=0.2)

    if logy:
        plt.yscale("log")
    if hline is not None:
        plt.axhline(hline, linestyle="--", alpha=0.8)
    if ylim is not None:
        plt.ylim(*ylim)

    plt.title(title)
    plt.xlabel("N_binary (binary horizon steps)")
    plt.ylabel(ylabel)
    plt.xticks(sorted(x))
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, out_name))
    plt.close()


def plot_tradeoff(df: pd.DataFrame, highlight_n: int | None = None):
    d = df.groupby("N_Binary")[["Norm_Objective", "Total Runtime"]].mean().reset_index().sort_values("N_Binary")
    x = d["Total Runtime"].values
    y = d["Norm_Objective"].values
    n = d["N_Binary"].values
    full_n = int(n.max())

    plt.figure(figsize=(10, 7))
    plt.plot(x, y, linestyle="--", alpha=0.6)
    plt.scatter(x, y, s=260, edgecolor="black")

    for i in range(len(n)):
        plt.text(x[i] * 1.03, y[i] + 0.02, f"N={int(n[i])}", fontsize=12, weight="bold")

    if highlight_n is not None and highlight_n in set(n):
        i = int(np.where(n == highlight_n)[0][0])
        plt.scatter([x[i]], [y[i]], s=420, edgecolor="black", linewidth=2.2)

    i_full = int(np.where(n == full_n)[0][0])
    plt.scatter([x[i_full]], [y[i_full]], s=520, edgecolor="black", linewidth=2.6)
    plt.text(x[i_full] * 1.02, y[i_full] + 0.08, "full horizon", fontsize=13, weight="bold")

    plt.xscale("log")
    plt.title("Trade-off: Runtime vs Normalized Objective")
    plt.xlabel("Total Runtime (seconds) [log scale]")
    plt.ylabel("Normalized Objective (%)")
    plt.grid(True, which="both", ls="--", alpha=0.5)

    ymin = np.nanmin(y) - 0.8
    ymax = np.nanmax(y) + 0.8
    if np.isfinite(ymin) and np.isfinite(ymax):
        plt.ylim(ymin, ymax)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "Tradeoff_Runtime_vs_NormObjective.png"))
    plt.close()


def main():
    df = load_all_runs(RESULTS_DIR)
    if df.empty:
        print("[ERROR] No results found for heuristic mode and d=1.0 under:", RESULTS_DIR)
        return

    df = add_normalized_objective(df)
    df.to_csv(os.path.join(OUT_DIR, "all_runs.csv"), index=False)

    summary = df.groupby("N_Binary")[[
        "Norm_Objective", "Total Runtime", "Acceptance Ratio", "Total Reallocation", "Total Power"
    ]].mean()
    print("\n=== SUMMARY (Means over TARGET_SEEDS) ===")
    print(summary.to_string(float_format=lambda x: f"{x:.6f}"))
    summary.to_csv(os.path.join(OUT_DIR, "summary_means.csv"))

    plot_line_with_band(mean_std_by_n(df, "Total Runtime"),
                        "Total Runtime vs N_binary (log y-axis)",
                        "Total Runtime (seconds)",
                        "Runtime_vs_N_logY_LINE.png",
                        logy=True)

    plot_line_with_band(mean_std_by_n(df, "Norm_Objective"),
                        "Normalized Objective vs N_binary",
                        "Objective (% of full horizon per seed)",
                        "2_NormObjective_vs_N_LINE.png") # Αφαιρέθηκε το hline=100.0

    plot_line_with_band(mean_std_by_n(df, "Total Power"),
                        "Total Power Consumption vs N_binary",
                        "Total Power (sum over horizon)",
                        "3_Power_vs_N_LINE.png")

    plot_line_with_band(mean_std_by_n(df, "Total Reallocation"),
                        "Total Reallocation Cost vs N_binary",
                        "Total Reallocation (sum over horizon)",
                        "4_Reallocation_vs_N_LINE.png")

    plot_line_with_band(mean_std_by_n(df, "Acceptance Ratio"),
                        "Acceptance Ratio vs N_binary",
                        "Acceptance Ratio (sum accepted / sum active)",
                        "5_Acceptance_vs_N_LINE.png",
                        ylim=(0, 1))

    plot_tradeoff(df, highlight_n=HIGHLIGHT_N)
    print("\n Saved plots + tables to:", OUT_DIR)


if __name__ == "__main__":
    main()