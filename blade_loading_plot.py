import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def read_xy(path):
    xs, ys = [], []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        xs.append(x); ys.append(y)
    return np.array(xs), np.array(ys)

ROOT = Path(r"")

FINE = "ss_resolved_fine_symmetric_atm_post_processing"
MEDIUM = "ss_resolved_medium_symmetric_atm_post_processing"
LEAKAGE = "ss_resolved_medium_leakage_post_processing"

STYLE = {
    "fine_shroud":      dict(ls="-"),
    "fine_mid":      dict(ls="--"),
    "medium":        dict(ls=":"),
    "leakage":       dict(ls="-."),
}
LABEL = {
    "fine_shroud": "Spanwise coordinate = 0.9",
    "fine_mid": "Spanwise coordinate = 0.5",
    "medium": "Medium case",
    "leakage": "Leakage case"
}
COMMON = dict(color="k", linewidth=1)

def split_sides(x, y, nbins=50):
    bins = np.linspace(x.min(), x.max(), nbins + 1)
    idx = np.clip(np.digitize(x, bins) - 1, 0, nbins - 1)
    mid = np.array([(y[idx == i].max() + y[idx == i].min()) / 2
                    if np.any(idx == i) else np.nan for i in range(nbins)])
    centers = (bins[:-1] + bins[1:]) / 2
    ok = ~np.isnan(mid)
    y_mid = np.interp(x, centers[ok], mid[ok])
    ps, ss = y >= y_mid, y < y_mid
    o1, o2 = np.argsort(x[ps]), np.argsort(x[ss])
    return (x[ps][o1], y[ps][o1]), (x[ss][o2], y[ss][o2])

def add_to_plot(path, ax, name):
    x, y = read_xy(path)
    x = (x - x.min()) / (x.max() - x.min())
    y = y/1000
    a, b = split_sides(x, y, nbins=50)
    ax.plot(*a, label=LABEL[name], **STYLE[name], **COMMON)
    ax.plot(*b, **STYLE[name], **COMMON)


def fine_cavitating_plot():
    fig, ax = plt.subplots(figsize=(5.9, 3.2), layout="constrained")
    add_to_plot(ROOT / FINE / "npsh_13.13_blade_loading_0.5.xy", ax, "fine_mid")
    add_to_plot(ROOT / FINE / "npsh_13.13_blade_loading_0.9.xy", ax, "fine_shroud")
    ax.set_ylim(0, 600)
    ax.legend(loc="lower right")
    ax.set_xlabel("Meridional coordinate (-)")
    ax.set_ylabel("Static pressure (kPa)")
    plt.savefig(ROOT / f"blade_loading_cavitating.pdf")
    plt.close()    

def medium_leakage_plot():
    fig, ax = plt.subplots(figsize=(5.9, 3.2), layout="constrained")
    add_to_plot(ROOT / MEDIUM / "npsh_60.00_blade_loading_0.5.xy", ax, "medium")
    add_to_plot(ROOT / LEAKAGE / "npsh_60.00_blade_loading_0.5.xy", ax, "leakage")
    ax.set_ylim(400, 900)
    ax.set_xlabel("Meridional coordinate (-)")
    ax.set_ylabel("Static pressure (kPa)")
    ax.legend(loc="lower right")
    plt.savefig(ROOT / f"blade_loading_medium_leakage.pdf")
    plt.close()    

if __name__ == "__main__":
    fine_cavitating_plot()
    medium_leakage_plot()