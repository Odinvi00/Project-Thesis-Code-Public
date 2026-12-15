import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from sweep_tools import read_report
import pymser

ROOT = Path(r"")
out = ROOT / "npsh_sweep_plots"
out.mkdir(exist_ok=True)

STYLE = {
    "coarse":      dict(ls="-",  marker="<"),
    "medium":      dict(ls="--", marker="s"),
    "fine":        dict(ls=":",  marker="^"),
    "atmv2":       dict(ls="-.", marker="D"),
    "fine_plane":  dict(ls=(0, (5, 1)), marker="v"),
    "zgb":         dict(ls=(0, (3, 1, 1, 1, 1, 1)), marker="P"),
    "leakage":     dict(ls=(0, (1, 1)), marker="X"),
    "temp":        dict(ls=(0, (5, 2, 1, 2)), marker="*"),
}
COMMON = dict(color="k", markersize=4, markerfacecolor="none", linewidth=1)

TEST_STYLE = dict(marker="o", s=25, facecolor="k", edgecolor="k",
                  zorder=5)

CASES = {
    "coarse":     ("ss_resolved_coarse_symmetric_atm",            "Coarse"),
    "medium":     ("ss_resolved_medium_symmetric_atm",            "Medium"),
    "fine":       ("ss_resolved_fine_symmetric_atm",              "Fine"),
    "atmv2":      ("ss_resolved_medium_symmetric_atmv2",          "ATM v2"),
    "fine_plane": ("ss_resolved_medium_symmetric_atm_fine_plane", "Fine in-plane"),
    "zgb":        ("zgb_resolved_fine_symmetric_atm",             "Fine, ZGB"),
    "leakage":    ("ss_resolved_medium_leakage",                  "Leakage"),
    "temp":       ("ss_resolved_medium_temp_adjusted",            "Temp. corrected"),
    "test":       ("",                                            "Framo test")
}

GROUPS = {
    "mesh":     ["coarse", "medium", "fine", "test"],
    "meshtype": ["medium", "atmv2", "fine_plane"],
    "physics":  ["medium", "leakage", "temp"],
    "model":    ["fine", "zgb"],
}

def split_points(report, points):
    split_points = []
    start = points[0]["Iteration"] - points[0]["iterations"]
    intervals = [i["iterations"] for i in points]
    n = start
    for interval in intervals:
        split_points.append(report[n: n + interval])
        n += interval
    return split_points

def batch_means_se(y, batch=400, min_batches=3):
    n = len(y) // batch
    if n < min_batches:
        return np.nan                                   # too short: fall back to uSE and flag it
    m = y[len(y) - n*batch:].reshape(n, batch).mean(axis=1)   # aligned to the end
    return m.std(ddof=1) / np.sqrt(n)

def parser(string):
    array = []
    for line in string.split("\n"):
        array.append(line.replace(",",".").split("\t"))
    df = pd.DataFrame(array)
    df.columns = ["flow", "head", "suc_press", "npsh"]
    for col, typ in zip(list(df.columns), [int, float, float, float]):
        df[col] = df[col].values.astype(typ)
    return df

BEP_data = """"flow"    "head"  "suc_press" "npsh"
"""
TEST_DATA = parser(BEP_data)

def load_case(name):
    case_dir, _ = CASES[name]
    result = ROOT / case_dir / "result.json"
    report = ROOT / case_dir / "last_point_report-file.out"
    points = json.loads(result.read_text()).get("points", [])
    report = read_report(report)["pressure_head"].values
    point_reports = split_points(report, points)
    df = pd.DataFrame(points)
    mser5_mean, mser5_std, mser5_utype = [], [], []    
    for point in point_reports:
        res = pymser.equilibrate(point, batch_size=5, uncertainty="uSE", print_results=False)
        y = np.asarray(res["equilibrated"], dtype=float)
        se_bm = batch_means_se(y)
        u = se_bm if np.isfinite(se_bm) else float(res["uncertainty"])
        u_type = "se_bm" if np.isfinite(se_bm) else "uSE"
        mser5_mean.append(float(res["average"]))
        mser5_std.append(float(u))
        mser5_utype.append(u_type)

    df["mser5_mean"] = mser5_mean
    df["mser5_std"] = mser5_std
    df["mser5_utype"] = mser5_utype
    p_ref = df["mser5_mean"].iloc[0]
    df["p_norm"] = df["mser5_mean"] / p_ref
    return df, p_ref

def plot_group(ax, names):
    for name in names:
        if name == "test":
            test_npsh, test_p = TEST_DATA["npsh"].values, TEST_DATA["head"].values
            p_ref = TEST_DATA.loc[TEST_DATA["npsh"] > 20, "head"].mean()
            test_p_norm = test_p/p_ref
            ax.scatter(test_npsh, test_p_norm, label = f"Test ($H_\\mathrm{{ref}}$ = {p_ref:.2f} m)", **TEST_STYLE)
            continue

        _, label = CASES[name]
        df, p_ref = load_case(name)
        ax.plot(df["npsh"], df["p_norm"], **COMMON, **STYLE[name],
            label=f"{label} ($H_\\mathrm{{ref}}$ = {p_ref:.2f} m)")

    ax.axhline(1.00, color="0.5", lw=0.8, ls="--")
    ax.axhline(0.97, color="0.5", lw=0.8, ls="--")
    ax.axvline(12.90, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("NPSH [m]")
    ax.set_ylabel("$H / H_\\mathrm{{ref}}$")

def make_figures(groups, out):
    for group_name, names in groups.items():
        fig, (ax, axz) = plt.subplots(1, 2, figsize=(5.9, 3.2), sharey=True,
                                      width_ratios=[2, 1], layout="constrained")
        plot_group(ax, names)
        plot_group(axz, names)
        axz.set_xlim(11.5, 16)                      # zoom window
        axz.set_ylabel("")                            # shared y, label once
        if group_name == "mesh":
            ax.set_ylim(0.955, 1.01)
        else:
            ax.set_ylim(0.955, 1.003)
        
        ax.legend(loc="lower right")
        plt.savefig(out / f"{group_name}_comparison.pdf")
        plt.close()    


def write_npsh_predictions(out):
    path = out / "NPSH3_values.txt"
    path.unlink(missing_ok=True)
    for name in CASES:
        if name == "test":
            continue
        df, p_ref = load_case(name)
        p_crit = 0.97 * p_ref
        npsh = df["npsh"].to_numpy()
        H = df["mser5_mean"].to_numpy()
        se = df["mser5_std"]

        past = H < p_crit
        if past.any():
            i3 = int(np.argmax(past))
            i0, i1 = i3 - 1, i3
            method = "interpolated"
        else:
            i0, i1 = len(df) - 2, len(df) - 1
            method = f"EXTRAPOLATED (max drop {1 - H.min()/p_ref:.2%})"
        method += f"\n\tDrop values: {np.array2string(1 - H/p_ref, precision=4)}\n\tNPSH values: {np.array2string(npsh, precision=2)}"
        method += f"\n\tHead values: {np.array2string(H, precision=4)}"
        m, b = np.polyfit(npsh[[i0, i1]], H[[i0, i1]], 1)
        npsh_crit = (p_crit - b) / m

        with open(path, "a") as f:
            f.write(f"{name}:\n")
            f.write(f"NPSH3 = {npsh_crit:.3f} m ({method})\n")
            f.write(f"H_ref = {p_ref:.3f} m\n")
            f.write(f"SE min/mean/max: {se.min():.4f} / {se.mean():.4f} / {se.max():.4f} m\n")
            f.write(f"SE at fit points: {se.iloc[i0]:.4f}, {se.iloc[i1]:.4f} m\n")
            f.write(f"uSE fallback used: {(df['mser5_utype'] == 'uSE').sum()} of {len(df)} points\n\n")
            hit = df["iterations"] >= 2000
            f.write(f"Max iter reached: {hit.sum()} of {len(df)} points"
            f" (NPSH: {np.array2string(npsh[hit.to_numpy()], precision=2)})\n")

if __name__ == "__main__":
    make_figures(GROUPS, out)
    #write_npsh_predictions(out)

    
