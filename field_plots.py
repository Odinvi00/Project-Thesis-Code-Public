"""Plot Fluent surface fields with matplotlib (no Fluent graphics involved)."""
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.tri as mtri


def split_flat_connectivity(flat):
    """[n0, i.., n1, i.., ...] -> list of index arrays."""
    flat = np.asarray(flat, dtype=int)
    faces, i = [], 0
    while i < len(flat):
        n = flat[i]
        faces.append(flat[i + 1:i + 1 + n])
        i += 1 + n
    return faces

# ---------------------------------------------------------------------------
# 1. Fetch from Fluent (check the API calls once in your PyFluent version)
# ---------------------------------------------------------------------------
def fetch_surface_field(solver, surface, field):
    """Return (vertices (N,3), faces [index arrays], node values (N,)) for one surface."""
    from ansys.fluent.core import (ScalarFieldDataRequest, SurfaceFieldDataRequest,
                                   SurfaceDataType)
    fd = solver.fields.field_data
    geom = fd.get_field_data(SurfaceFieldDataRequest(
        surfaces=[surface],
        data_types=[SurfaceDataType.Vertices, SurfaceDataType.FacesConnectivity],
        flatten_connectivity=True))
    g = geom[surface]
    vals = fd.get_field_data(ScalarFieldDataRequest(
        field_name=field, surfaces=[surface], node_value=True))
    
    vertices = np.asarray(g.vertices).reshape(-1, 3)
    faces = split_flat_connectivity(g.connectivity)
    values = np.asarray(vals[surface]).ravel()
    return vertices, faces, values


def save_surface_arrays(path, vertices, faces, values):
    """Keep the raw data (a few MB) so plots can be redrawn later without Fluent."""
    lengths = np.array([len(f) for f in faces])
    np.savez_compressed(path, vertices=vertices, values=values,
                        face_lengths=lengths, face_indices=np.concatenate(faces))


def load_surface_arrays(path):
    d = np.load(path)
    faces = np.split(d["face_indices"], np.cumsum(d["face_lengths"])[:-1])
    return d["vertices"], faces, d["values"]


# ---------------------------------------------------------------------------
# 2. Plot (pure numpy / matplotlib)
# ---------------------------------------------------------------------------
def triangulate(faces):
    """Split polygons (tri / quad / n-gon) into triangles as a fan."""
    tris = [[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)]
    return np.asarray(tris, dtype=int)


def blade_side_mask(vertices, tris, side, flip=False):
    """Mask triangles not on the requested blade side ("a" or "b").

    Uses the sign of the face normal's tangential component (along e_theta about z).
    Which sign is the suction side depends on the rotation direction and on how
    Fluent orders the face nodes: plot both once and see where the vapor is,
    then set flip=True if "a" turns out to be the wrong one.
    """
    p0, p1, p2 = (vertices[tris[:, k]] for k in range(3))
    normal = np.cross(p1 - p0, p2 - p0)
    centre = (p0 + p1 + p2) / 3
    r = np.hypot(centre[:, 0], centre[:, 1])
    e_theta = np.column_stack([-centre[:, 1] / r, centre[:, 0] / r, np.zeros(len(r))])
    sign = np.sign((normal * e_theta).sum(axis=1)) * (-1 if flip else 1)
    keep = sign > 0 if side == "a" else sign < 0
    return ~keep


def plot_surface_field(vertices, faces, values, out, *, view="meridional", side=None,
                       flip_side=False, from_negative_z=False,
                       label="Vapor volume fraction", vmin=0.0,
                       vmax=1.0, cmap="viridis", title=None):
    """Plot a surface field projected on a plane and save it (png, pdf, eps, svg ...).

    view: "meridional" plots radius against z (good for blades),
          "axial" projects onto x-y, looking along the rotation axis.
    from_negative_z: for the axial view, look from the -z side (mirrors the x axis).
    side: None for the whole surface, or "a"/"b" to show one side of a blade only;
          without it, both blade sides project onto the same area and overlap.
    """
    x, y, z = vertices.T
    if view == "meridional":
        u, v, ulabel, vlabel = z, np.hypot(x, y), "z [m]", "r [m]"
    elif view == "axial":
        u, v, ulabel, vlabel = x, y, "x [m]", "y [m]"
    else:
        raise ValueError(f"unknown view: {view!r}")

    tris = triangulate(faces)
    mask = blade_side_mask(vertices, tris, side, flip_side) if side else None
    tri = mtri.Triangulation(u, v, tris, mask=mask)

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    pc = ax.tripcolor(tri, values, shading="gouraud", cmap=cmap,
                      vmin=vmin, vmax=vmax, rasterized=True)   # mesh as raster, text/axes vector
    fig.colorbar(pc, ax=ax, label=label)
    ax.set_aspect("equal")
    if view == "axial" and from_negative_z:
        ax.invert_xaxis()
    ax.set_xlabel(ulabel)
    ax.set_ylabel(vlabel)
    if title:
        ax.set_title(title)
    out = Path(out)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_surface_3d(vertices, faces, values, out, *, elev=-90.0, azim=-90.0, roll=0.0,
                    side=None, flip_side=False, label="Vapor volume fraction",
                    vmin=0.0, vmax=1.0, cmap="viridis", title=None, shade=True,
                    perspective=True, show_axes=False, zoom=1.0, figsize=(6, 5), dpi=300):
    """3D view of a surface field with simple lighting for depth.

    elev/azim/roll: camera angles in degrees (matplotlib's view_init).
        elev=-90 looks from the -z side along the rotation axis; e.g. elev=-60,
        azim=-60 gives an oblique view from below.
    shade: darken faces turned away from the camera, which is what gives the depth cue.
    zoom: >1 enlarges the drawing inside the axes box; too large clips the edges.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import Normalize

    tris = triangulate(faces)
    if side:
        tris = tris[~blade_side_mask(vertices, tris, side, flip_side)]
    polys = vertices[tris]                                   # (n, 3, 3)
    e, a = np.radians(elev), np.radians(azim)
    to_camera = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    n = np.cross(polys[:, 1] - polys[:, 0], polys[:, 2] - polys[:, 0])
    facing = (n @ to_camera) > 0          # flip to < 0 if everything disappears
    tris, polys = tris[facing], polys[facing]
    face_vals = values[tris].mean(axis=1)

    norm = Normalize(vmin=vmin, vmax=vmax)
    cm = matplotlib.colormaps[cmap]
    colors = cm(norm(face_vals))

    if shade:
        to_camera = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        n = np.cross(polys[:, 1] - polys[:, 0], polys[:, 2] - polys[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
        light = np.abs(n @ to_camera)                        # two-sided: 1 facing camera, 0 edge-on
        colors[:, :3] *= (0.45 + 0.55 * light)[:, None]

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    coll = Poly3DCollection(polys, facecolors=colors, edgecolors="none", linewidths=0,
                            antialiased=False)           # avoids faint seams between faces
    coll.set_rasterized(True)                                # mesh as raster, labels vector
    ax.add_collection3d(coll)

    used = np.unique(tris)
    lo, hi = vertices[used].min(axis=0), vertices[used].max(axis=0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=zoom)                # true proportions, no distortion
    ax.view_init(elev=elev, azim=azim, roll=roll)
    ax.set_proj_type("persp", focal_length=0.6) if perspective else ax.set_proj_type("ortho")
    if show_axes:
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    else:
        ax.set_axis_off()

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    fig.colorbar(sm, ax=ax, label=label, shrink=0.75)
    if title:
        ax.set_title(title)
    out = Path(out)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out



if __name__ == "__main__":
    ROOT = Path(r"")
    CASES = {
        "coarse":     ("ss_resolved_coarse_symmetric_atm",            "Coarse"),
        "medium":     ("ss_resolved_medium_symmetric_atm",            "Medium"),
        "fine":       ("ss_resolved_fine_symmetric_atm",              "Fine"),
        "atmv2":      ("ss_resolved_medium_symmetric_atmv2",          "Medium, ATM v2"),
        "fine_plane": ("ss_resolved_medium_symmetric_atm_fine_plane", "Medium, fine in-plane"),
        "zgb":        ("zgb_resolved_fine_symmetric_atm",             "Fine, ZGB"),
        "leakage":    ("ss_resolved_medium_leakage",                  "Medium, leakage"),
        "temp":       ("ss_resolved_medium_temp_adjusted",            "Medium, temp. corrected"),
        "test":       ("",                                            "Framo test")
    }

    STUDY_CASES = [folder for key, (folder, _) in CASES.items() if key != "test"]

    for case in STUDY_CASES:
        for npz in sorted((ROOT / case / "plots").glob("*.npz")):
            vertices, faces, values = load_surface_arrays(npz)
            plot_surface_3d(vertices, faces, values, npz.with_suffix(".png"),
                            side="a", roll=180)   # same args as before
            print("done", case, npz.stem)