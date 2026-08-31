import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.getcwd(), "results")
OUT_DIR = os.path.join(RESULTS_DIR, "plots_rempc_heuristic")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_SEEDS = list(range(1, 24))
TARGET_SEEDS = set(TARGET_SEEDS)
# TARGET_SEEDS.remove(7)
# TARGET_SEEDS.remove(10)
# TARGET_SEEDS.remove(15)
# TARGET_SEEDS.remove(17)
# TARGET_SEEDS.remove(18)
TARGET_SEEDS = list(TARGET_SEEDS)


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

        run_path = os.path.join(root, "mpc.pkl")
        with open(run_path, "rb") as f:
            res = pickle.load(f)

        heur_df = pd.DataFrame(res)
        if heur_df.empty:
            continue

        baseline_path = os.path.join(
            results_dir, f"test_{seed}", "heuristic", "d_1.0", "n_8", "mpc.pkl"
        )
        if not os.path.exists(baseline_path):
            continue

        with open(baseline_path, "rb") as f:
            optimal = pickle.load(f)

        opt_df = pd.DataFrame(optimal)
        if opt_df.empty:
            continue

        if "time" not in heur_df.columns:
            heur_df["time"] = np.arange(len(heur_df))
        if "time" not in opt_df.columns:
            opt_df["time"] = np.arange(len(opt_df))

        heur_df = heur_df.sort_values("time").reset_index(drop=True)
        opt_df = opt_df.sort_values("time").reset_index(drop=True)

        if "objective" not in heur_df.columns:
            heur_df["objective"] = 0.0
        if "objective" not in opt_df.columns:
            opt_df["objective"] = 0.0

        heur_df["objective"] = pd.to_numeric(heur_df["objective"], errors="coerce").fillna(0.0)
        opt_df["objective"] = pd.to_numeric(opt_df["objective"], errors="coerce").fillna(0.0)

        if "info" in heur_df.columns:
            heur_df["runtime"] = heur_df["info"].apply(
                lambda x: float(x.get("runtime", 0.0)) if isinstance(x, dict) else 0.0
            )
        else:
            heur_df["runtime"] = 0.0

        opt_by_time = opt_df.groupby("time", as_index=False)["objective"].sum()
        heur_by_time = heur_df.groupby("time", as_index=False).agg({
            "objective": "sum",
            "runtime": "sum"
        })

        merged = pd.merge(
            heur_by_time,
            opt_by_time,
            on="time",
            how="outer",
            suffixes=("_heuristic", "_optimal")
        ).fillna(0.0)

        merged = merged.sort_values("time").reset_index(drop=True)

        for _, row in merged.iterrows():
            rows.append({
                "Seed": seed,
                "time": int(row["time"]),
                "D_Percentage": d_val,
                "L_Val": L_val,
                "Objective_Heuristic": float(row["objective_heuristic"]),
                "Objective_Optimal": float(row["objective_optimal"]),
                "Runtime": float(row["runtime"]),
            })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = out.sort_values(["Seed", "L_Val", "D_Percentage", "time"]).reset_index(drop=True)
    return out


def add_cumulative_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    group_cols = ["Seed", "L_Val", "D_Percentage"]

    out["Cumulative_Objective_Heuristic"] = (
        out.groupby(group_cols)["Objective_Heuristic"].cumsum()
    )

    out["Cumulative_Objective_Optimal"] = (
        out.groupby(group_cols)["Objective_Optimal"].cumsum()
    )

    out["Cumulative_Runtime"] = (
        out.groupby(group_cols)["Runtime"].cumsum()
    )

    denom = out["Cumulative_Objective_Optimal"].replace(0.0, np.nan)
    out["Cumulative_Normalized_Objective"] = 100.0 * out["Cumulative_Objective_Heuristic"] / denom
    out["Cumulative_Normalized_Objective"] = (
        out["Cumulative_Normalized_Objective"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    return out


def _style_map(configs):
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    return {
        cfg: (colors[i % len(colors)], markers[i % len(markers)])
        for i, cfg in enumerate(configs)
    }


def plot_cumulative_normalized_objective(df: pd.DataFrame, out_dir: str):
    if df.empty:
        print("No data available for cumulative normalized objective plot.")
        return

    mean_df = (
        df.groupby(["L_Val", "D_Percentage", "time"])["Cumulative_Normalized_Objective"]
        .mean()
        .reset_index()
    )

    configs = sorted(
        mean_df[["L_Val", "D_Percentage"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    styles = _style_map(configs)

    plt.figure(figsize=(10, 6))

    for cfg in configs:
        L_val, d_val = cfg
        sub = mean_df[
            (mean_df["L_Val"] == L_val) &
            (mean_df["D_Percentage"] == d_val)
        ].sort_values("time")

        color, marker = styles[cfg]

        plt.plot(
            sub["time"],
            sub["Cumulative_Normalized_Objective"],
            marker=marker,
            color=color,
            linewidth=3.0,
            alpha=1.0,
            label=f"L={L_val}, d={d_val}"
        )

    plt.xlabel("Time Step")
    plt.ylabel("Cumulative Normalized Objective (%)")
    plt.title("Cumulative Normalized Objective Over Time for Heuristic ReMPC")
    plt.grid(True, ls="--", alpha=0.6)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cumulative_normalized_objective.png"))
    plt.close()


def plot_cumulative_runtime(df: pd.DataFrame, out_dir: str):
    if df.empty:
        print("No data available for cumulative runtime plot.")
        return

    mean_df = (
        df.groupby(["L_Val", "D_Percentage", "time"])["Cumulative_Runtime"]
        .mean()
        .reset_index()
    )

    configs = sorted(
        mean_df[["L_Val", "D_Percentage"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    styles = _style_map(configs)

    plt.figure(figsize=(10, 6))

    for cfg in configs:
        L_val, d_val = cfg
        sub = mean_df[
            (mean_df["L_Val"] == L_val) &
            (mean_df["D_Percentage"] == d_val)
        ].sort_values("time")

        color, marker = styles[cfg]

        plt.plot(
            sub["time"],
            sub["Cumulative_Runtime"],
            marker=marker,
            color=color,
            linewidth=3.0,
            alpha=1.0,
            label=f"L={L_val}, d={d_val}"
        )

    plt.xlabel("Time Step")
    plt.ylabel("Cumulative Runtime (sec)")
    plt.title("Cumulative Runtime Over Time for Heuristic ReMPC")
    plt.grid(True, ls="--", alpha=0.6)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cumulative_runtime.png"))
    plt.close()


def main():
    df = load_heuristic_runs(RESULTS_DIR)

    if df.empty:
        print("No heuristic data found!")
        return

    df = add_cumulative_columns(df)

    df.to_csv(os.path.join(OUT_DIR, "heuristic_timeseries_summary.csv"), index=False)

    plot_cumulative_normalized_objective(df, OUT_DIR)
    plot_cumulative_runtime(df, OUT_DIR)

    print(f"All plots saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
