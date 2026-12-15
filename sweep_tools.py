import pandas as pd
import ansys.fluent.core as pyfluent
import json, time
from dataclasses import dataclass
from pathlib import Path
import fluent_case_setup as fcs
import shutil
import matplotlib
matplotlib.use("Agg")          # no window: safe on Remote Desktop and on the cluster
import field_plots as fp
import os
import socket

@dataclass
class SweepConfig:
    npsh_initial: float = 60
    npsh_step_fraction: float = 0.2
    min_step: float = 0.2
    drop_critical: float = 0.03
    drop_stop: float = 0.04
    max_iter: int = 2000
    report_last_n_iterations: int = 100
    npsh_min: float = 5
    zones: tuple[str, ...] = ("s1", "r1")
    mode: str = "single_passage"
    keep_all_data: bool = False
    npsh_values: tuple[float, ...] | None = None


# Detect machine and Launch Fluent
MACHINES = {
    "name": dict(
        root="path",
        processor_count=None,
        additional_arguments="",
        ui_mode="no_gui",
    ),
}

def detect_machine() -> str:
    """NPSH_MACHINE env var > Slurm job > hostname."""
    if name := os.environ.get("NPSH_MACHINE"):
        return name
    if "SLURM_JOB_ID" in os.environ:
        return "idun"
    return socket.gethostname().lower()

def machine_profile(name: str | None = None) -> dict:
    name = name or detect_machine()
    if name not in MACHINES:
        raise KeyError(f"No machine profile for {name!r}; add it to MACHINES "
                       f"(known: {list(MACHINES)})")
    prof = dict(MACHINES[name], name=name)
    if prof["processor_count"] is None:
        prof["processor_count"] = int(os.environ.get("SLURM_NTASKS", 1))
    prof["root"] = Path(prof["root"])
    return prof

def launch(prof: dict, **overrides):
    import ansys.fluent.core as pf
    opts = dict(precision="double", dimension=3, mode="solver",
                processor_count=prof["processor_count"],
                ui_mode=prof["ui_mode"],
                additional_arguments=prof["additional_arguments"],
                start_timeout=300)
    opts.update(overrides)
    print(f"[launch] {prof['name']}: {opts}")
    return pf.launch_fluent(**opts)

# Prepare Case / Data
def prepare_case(solver, run, out, sweepcfg):
    source = run["source"]
    from_data = False
    if "mesh" in source:
        base_case = out / "base_case.cas.h5"
        if base_case.exists():
            solver.settings.file.read_case(file_name=str(base_case))
            solver.settings.solution.initialization.initialize()
        else:
            if sweepcfg.mode == "full_pump":
                cfg = fcs.FullPumpConfig(**run.get("setup", {}))
                fcs.build_case(solver, cfg, out, Path(source["mesh"]), mode="full_pump")
            else:
                cfg = fcs.SetupConfig(**run.get("setup", {}))
                fcs.build_case(solver, cfg, out, Path(source["mesh"]))
    elif "case" in source:
        solver.settings.file.read_case(file_name=str(source["case"]))
        if "data" in source:
            from_data = True
            solver.settings.file.read_data(file_name=str(source["data"]))
        else:
            solver.settings.solution.initialization.initialize()
    else:
        raise ValueError(f"source needs 'mesh' or 'case' file, got {list(source)}")

    return from_data

# Cavitaion model setup
def cavitation_options(
        model, 
        bubble_number=1e+13, 
        bubble_radius=1e-06,
        nucleation_site_volume_fraction=0.0005,
        evaporation_coefficient=50,
        condensation_coefficient=0.01,
        turbulence_coefficient=0, 
        vaporization_pressure_value=3540
        ):
    # run function with *cavitation_options() to unpack tuple
    # Use as input for solver.settings.define.phases.set_domain_properties.interaction_domain.heat_mass_reactions.mass_transfer()

    # Create output tuple head
    head = (1, "yes", "liquid", "vapor", "cavitation")
    # Output model parameters
    if model=="SS":
        model_out = ("1", "yes", bubble_number)
    elif model=="ZGB":
        model_out = ("0", "yes", bubble_radius, nucleation_site_volume_fraction, evaporation_coefficient, condensation_coefficient)
    else:
        raise ValueError("Invalid cavitation model")
    # Output turbulence coefficient
    if turbulence_coefficient==0:
        turb_out = ("no",)
    else:
        turb_out = ("yes", turbulence_coefficient)
    # Output vaporization pressure
    vap_out = ("yes", "constant", vaporization_pressure_value)
    return head + model_out + turb_out + vap_out

# Set cavitation
def set_cavitation(solver, params):
    solver.tui.define.phases.set_domain_properties.interaction_domain.heat_mass_reactions.mass_transfer(
        *cavitation_options(**params)
    )
    mt = solver.settings.setup.models.multiphase.phase_interaction.mass_transfer_list
    print(mt[0](), flush=True)

# Report file parsing into dataframe
def read_report(path):
    # Reads in standard fluent .out file
    with open(path) as f:
        for i, line in enumerate(f):
            if i == 2:
                cols = line.strip().strip("()").replace('"', "").split()
                break
    df = pd.read_csv(path, sep="\\s+", names=cols, skiprows=3, on_bad_lines="skip", engine="python")
    df[cols[0]] = df[cols[0]].astype(int)
    df[cols[1:]] = df[cols[1:]].astype(float)
    return df

# Set NPSH value
def set_npsh(solver, npsh):
    try:
        solver.settings.setup.named_expressions["npsh_target_expr"].definition = f"{npsh} [m]"
    except: # for old name scheme
        solver.settings.setup.named_expressions["NPSH_target"].definition = f"{npsh} [m]"

# Run calculation settings
def run_solver(solver, cfg, skip_conv_check=300):
    rep = solver.settings.solution.monitor.convergence_conditions.convergence_reports["report-convergence-h"]
    tol = rep.stop_criterion()
    rep.stop_criterion = 1e-12
    run_calculation = solver.settings.solution.run_calculation
    run_calculation.parameters.iter_count = skip_conv_check
    try:
        run_calculation.calculate()
    finally:
        rep.stop_criterion = tol
    run_calculation.parameters.iter_count = cfg.max_iter - skip_conv_check
    run_calculation.calculate()

# NOT IN USE (breaks when graphics are off)
# Save vapor fraction contour
def save_contour(solver, path):
    graphics = solver.settings.results.graphics

    if graphics.picture.use_window_resolution.is_active():
        graphics.picture.use_window_resolution = False

    graphics.picture.x_resolution = 1920
    graphics.picture.y_resolution = 1080

    graphics.contour["contour-vapor-fraction"].display()
    graphics.views.auto_scale()

    graphics.picture.save_picture(file_name=str(path))

# Save vapor fraction field data
import field_plots as fp

def save_blade_snapshot(solver, out, npsh, 
                        *, surface="r1-blade", field="vapor-vof", 
                        views=((-60, -60),), fmt="png"):
    folder = out / "plots"
    folder.mkdir(exist_ok=True)
    stem = f"{surface}_{field}_npsh_{npsh:.2f}"
    try:
        v, f, val = fp.fetch_surface_field(solver, surface, field)
        fp.save_surface_arrays(folder / f"{stem}.npz", v, f, val)
        for elev, azim in views:
            fp.plot_surface_3d(v, f, val, folder / f"{stem}_e{elev}_a{azim}.{fmt}",
                               elev=elev, azim=azim,
                               title=f"NPSH = {npsh:.2f} m")
    except Exception as e:
        print(f"[snapshot] NPSH {npsh:.2f}: {e!r}")

# Make result dictionary from report file over last n iterations
def summarize_report(report, cfg):
    df = report.tail(cfg.report_last_n_iterations)
    result = {}
    for col_name, col_data in df.items():
            if col_name in ("pressure_head", "vapor_fraction_impeller"):
                result[col_name+"_mean"] = col_data.mean()
                result[col_name+"_std"] = col_data.std()
            elif col_name == "Iteration":
                result[col_name] = int(col_data.iloc[-1])
            else:
                result[col_name] = col_data.mean()
    return result

# Adjust NPSH based on 
def next_npsh(npsh, drop, cfg):
    step = max(cfg.npsh_step_fraction * npsh * (1 - max(drop / cfg.drop_critical, 0)), cfg.min_step)
    npsh_new = npsh - step
    return npsh_new

# Save Fluent case
def save_case(solver, path):
    path.unlink(missing_ok = True)
    solver.settings.file.write(
        file_type="case", 
        file_name=str(path),
    )

# Save Fluent data
def save_data(solver, path):
    solver.settings.file.write(
        file_type="data", 
        file_name=str(path)
    )

# Get last iteration from report file
def last_iteration(path):
    if path.exists():
        df = read_report(path)
        return df["Iteration"].iloc[-1]
    else:
        return 0

# Run warm-up without cavitation model
def run_warm_up(solver, cfg, iter_count=300):
    eq = solver.settings.solution.controls.equations
    eq["mp"] = False # Disable multiphase equation

    mp = solver.settings.setup.models.multiphase
    mt = mp.phase_interaction.mass_transfer_list
    m = mt[0]
    m.mt_method = 'none'

    i = solver.settings.solution.initialization
    i.patch.calculate_patch(
        domain = "vapor",
        cell_zones = list(cfg.zones),
        variable = 'mp',
        value = 0.0,
    )

    if cfg.mode == "full_pump":
        pt = solver.settings.solution.run_calculation.pseudo_time_settings.time_step_method
        pt.time_step_size_scale_factor = 0.25

        me = solver.settings.solution.methods
        ds = me.spatial_discretization.discretization_scheme

        discretization_scheme_warmup = dict(
            mom = "first-order-upwind",
            mp = "quick",
            k = "first-order-upwind",
            omega = "first-order-upwind"
        )

        discretization_scheme_normal = {}

        for setting, value in discretization_scheme_warmup.items():
            discretization_scheme_normal[setting] = ds[setting]()
            ds[setting] = value

    print("Starting warm-up run", flush=True)
    print("slip:", mp.mixture_parameters.slip_velocity_on(), flush=True)
    print("mass transfer:", mp.phase_interaction.mass_transfer_list(), flush=True)
    solver.settings.solution.run_calculation.iterate(iter_count=iter_count)

    if cfg.mode == "full_pump":     
        print("Switch to normal discretization schemes", flush=True)
        for setting, value in discretization_scheme_normal.items():
            ds[setting] = value
        solver.settings.solution.run_calculation.iterate(iter_count=100)

        print("Set time scale factor to 1", flush=True)
        pt.time_step_size_scale_factor = 1
        solver.settings.solution.run_calculation.iterate(iter_count=100)

    eq["mp"] = True # Re-enable multiphase equation
    m.mt_method = 'cavitation'
    print("Warm-up run complete", flush=True)

def find_resume(out):
    rj = out / "result.json"
    if not rj.exists():
        return None
    points = json.loads(rj.read_text()).get("points", [])
    if not points:
        return None
    data = out / f"npsh_{float(points[-1]["npsh"]):.2f}.dat.h5"
    return (points, data) if data.exists() else None

# Run point
REPORT = "report-file.out"
    
def run_point(solver, out, npsh, cfg):
    start = last_iteration(out / REPORT)
    set_npsh(solver, npsh)
    run_solver(solver, cfg)
    report = read_report(out / REPORT)
    rows = report[report["Iteration"] > start]
    if rows.empty:
        raise RuntimeError(f"No iterations at NPSH {npsh:.2f}: solver stopped (divergence?)")
    point = {"npsh": npsh, "iterations": len(rows), **summarize_report(rows, cfg)}
    save_blade_snapshot(solver, out, npsh)
    return point

def head_drop(points):
    drop = 1 - points[-1]["pressure_head_mean"] / points[0]["pressure_head_mean"]
    return drop

def shift_pressure(solver, d_npsh, cfg):
    sve = solver.settings.solution.report_definitions.single_valued_expression
    if "rhog" not in sve.get_object_names():
        sve.create("rhog")
        sve["rhog"].definition = "g_const_expr * rho_pump_expr"

    cffs = solver.settings.results.custom_field_functions
    if "shift-pressure" in cffs.get_object_names():
        cffs.delete("shift-pressure")

    a = f"absolute_pressure + rhog<rd> * ({d_npsh})"   
    expr = f"({a} + sat_vapor_press_1 + abs({a} - sat_vapor_press_1)) / 2"
    cffs.create("shift-pressure", expr)
    solver.settings.solution.initialization.patch.calculate_patch(
        domain="mixture",
        cell_zones= list(cfg.zones),
        variable="pressure",
        use_custom_field_function=True,
        custom_field_function_name="shift-pressure" 
    )

def npsh_schedule(points, cfg):
    if cfg.npsh_values:
        done = {round(p["npsh"], 2) for p in points}
        left = [v for v in cfg.npsh_values if round(v, 2) not in done]
        return left[0] if left else None
    if not points:
        return cfg.npsh_initial
    last = points[-1]
    if last["drop"] > cfg.drop_stop:
        return None
    npsh = next_npsh(last["npsh"], last["drop"], cfg)
    return npsh if npsh > cfg.npsh_min else None

class SnapshotKeeper:
    """Keep the first data file and the two around the critical drop. Delete others"""
    def __init__(self, drop_critical, keep_all=False):
        self.drop_critical = drop_critical
        self.keep_all = keep_all
        self.keep, self.prev, self.crossed = set(), None, False

    def add(self, path, drop):
        if self.keep_all:
            return
        if self.prev is None:
            self.keep.add(path)
        if not self.crossed and drop > self.drop_critical:
            self.crossed = True
            self.keep.add(path)
            if self.prev is not None:
                self.keep.add(self.prev)
        if self.prev is not None and self.prev not in self.keep:
            self.prev.unlink(missing_ok=True)
        self.prev = path

def run_sweep(solver, out, cfg, points=None):
    points = list(points or [])

    keeper = SnapshotKeeper(cfg.drop_critical, cfg.keep_all_data)
    for p in points:
        keeper.add(out / f"npsh_{p["npsh"]:.2f}.dat.h5", p["drop"])

    while (npsh := npsh_schedule(points, cfg)) is not None:
        if points:
            shift_pressure(solver, npsh - points[-1]["npsh"], cfg)

        point = run_point(solver, out, npsh, cfg)
        points.append(point)
        drop = head_drop(points)
        point["drop"] = drop

        data = out / f"npsh_{npsh:.2f}.dat.h5"
        save_data(solver, data)
        (out / "result.json").write_text(json.dumps({"time": time.ctime(), "points": points}, indent=2))
        shutil.copy(out / REPORT, out / "last_point_report-file.out")
        keeper.add(data, drop)

    return points

