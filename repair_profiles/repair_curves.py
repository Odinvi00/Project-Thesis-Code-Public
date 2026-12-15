import numpy as np
from pathlib import Path

ROOT = Path(r"Project-Thesis\repair_profiles")
print(ROOT)
original = ROOT / "Geometri_kurvefiler"
out = ROOT / "Repaired_curve_profiles"
print(out)
out.mkdir(exist_ok=True)

curve_files = list(original.glob("*_profile.curve"))

def read_curve_file(curve_file_path):
    curve_file = curve_file_path.read_text().splitlines()
    profiles, name, pts = {}, None, []
    for line in curve_file:
        s = line.strip()
        if s.startswith("#"):
            if name is not None:
                profiles[name] = np.array(pts)
            name, pts = s.lstrip("#").strip(), []
        elif s:
            pts.append([float(x) for x in s.split()])
    if name is not None:
        profiles[name] = np.array(pts)
    return profiles


def turn_angles(p):
    d = np.diff(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((d[:-1] * d[1:]).sum(axis=1), -1, 1)))

def remove_folds(name, p, limit_deg=30.0):
    removed = None
    t = turn_angles(p)
    bad = np.flatnonzero(t > limit_deg)
    bad = bad[~np.isin(bad, [0, len(t)-1])] # Remove cut off trailing edge points if listed
    if bad.size > 0:
        remove_idx = bad[::2]+1
        print(f"Removed point(s) {p[remove_idx]} of {name}, turn angle {t[remove_idx-1]}")
        dist_old = [np.linalg.norm(p[remove_idx]-p[remove_idx-1]), np.linalg.norm(p[remove_idx+1]-p[remove_idx])]
        dist_new = np.linalg.norm(p[remove_idx+1]-p[remove_idx-1])
        print(f"Distance between cut-point and adjacent points: {dist_old}")
        print(f"Distance between points after removal: {dist_new}")
        p = np.delete(p, remove_idx, axis=0)
    return p

def write_curve_file(fname, profiles):
    with open(out / fname, "w") as f:
        for name, pts in profiles.items():
            f.write(f"# {name}\n")
            for x, y, z in pts:
                f.write(f"{x:15.10g} {y:15.10g} {z:15.10g}\n")
        f.write("\n")


for path in curve_files:
    print(path.stem)
    profiles = read_curve_file(path)
    print(profiles.keys())
    new_profiles = {}
    for name, p in profiles.items():
        new_profiles[name] = remove_folds(name, p)
    write_curve_file(path.stem+"_rep.curve", new_profiles)

    




    
