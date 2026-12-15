"""Plot a few curve points pasted as text, numbered, with turn angles."""
import numpy as np
import matplotlib.pyplot as plt

POINTS = """
x   y   z
"""
SCALE = 1000          # m -> mm
SHARP_DEG = 60        # turns above this are marked red


def parse_points(text):
    rows = [line.split()[:3] for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    return np.array(rows, dtype=float)


def turn_angles(p):
    d = np.diff(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((d[:-1] * d[1:]).sum(axis=1), -1, 1)))


def plot_points(p, sharp_deg=SHARP_DEG, unit="mm", out=None):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    turn = turn_angles(p)
    for i, l in enumerate(seg):
        t = f"   turn at {i + 1}: {turn[i]:6.1f} deg" if i < len(turn) else ""
        print(f"seg {i:2d}->{i + 1:2d}: {l:8.3f} {unit}{t}")
    sharp = [i + 1 for i, t in enumerate(turn) if t > sharp_deg]

    # best-fit plane for a flat view of the curve
    c = p.mean(axis=0)
    _, s, vt = np.linalg.svd(p - c)
    flat = (p - c) @ vt[:2].T
    print(f"deviation from best-fit plane: {s[2] / np.sqrt(len(p)):.3g} {unit}")

    fig = plt.figure(figsize=(12, 5), constrained_layout=True)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot(*p.T, "-o", ms=4)
    if sharp:
        ax.scatter(*p[sharp].T, color="red", s=60, depthshade=False,
                   label=f"turn > {sharp_deg}°")
        ax.legend(fontsize=8, loc="upper left")
    for i, q in enumerate(p):
        ax.text(*q, f" {i}", fontsize=9)
    ax.set_xlabel(f"x [{unit}]"); ax.set_ylabel(f"y [{unit}]"); ax.set_zlabel(f"z [{unit}]")
    ax.set_title("Points (numbered in input order)")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(*flat.T, "-o", ms=4)
    if sharp:
        ax2.scatter(*flat[sharp].T, color="red", s=60, zorder=5)
    for i, r in enumerate(flat):
        ax2.annotate(str(i), r, textcoords="offset points", xytext=(4, 4), fontsize=9)
    ax2.set_aspect("equal")
    ax2.set_xlabel(f"[{unit}]"); ax2.set_ylabel(f"[{unit}]")
    ax2.set_title("Projected onto best-fit plane")

    if out:
        fig.savefig(out, dpi=150)
    plt.show()


if __name__ == "__main__":
    plot_points(parse_points(POINTS) * SCALE)