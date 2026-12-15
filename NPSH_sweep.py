from pathlib import Path
import sys
import sweep_tools as st
import json, time, traceback
from dataclasses import replace
import pandas as pd
import shutil

PROF = st.machine_profile()          # picks the right paths for this computer
ROOT = PROF["root"]
MESH_DIR = ROOT / "mesh_files"

DEFAULT = st.SweepConfig()
REPORT = "report-file.out"

RUNS = {
    "ss_resolved_medium_symmetric_atm": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_medium_symmetric_atm.def"),
        setup=dict(),
        cavitation=dict(model="SS"),
        sweep=dict(),
    ),
    "ss_resolved_medium_symmetric_atmv2": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_medium_symmetric_atmv2.def"),
        setup=dict(),
        cavitation=dict(model="SS"),
        sweep=dict(),
    ),
    "ss_resolved_coarse_symmetric_atm": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_coarse_symmetric_atm.def"),
        setup=dict(),
        cavitation=dict(model="SS"),
        sweep=dict(),
    ),
    "ss_resolved_fine_symmetric_atm": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_fine_symmetric_atm.def"),
        setup=dict(),
        cavitation=dict(model="SS"),
        sweep=dict(),
    ),
    "zgb_resolved_fine_symmetric_atm": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_fine_symmetric_atm.def"),
        setup=dict(),
        cavitation=dict(model="ZGB"),
        sweep=dict(),
    ),
    "ss_resolved_medium_symmetric_atm_fine_plane": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_medium_symmetric_atm_fine_plane.def"),
        setup=dict(),
        cavitation=dict(model="SS"),
        sweep=dict(),
    ),
    "ss_resolved_medium_full_pump" : dict(
        source=dict(mesh=MESH_DIR / "prelude_360_resolved_medium.def"),
        setup=dict(),
        cavitation=dict(model="SS"),
        sweep=dict(max_iter = 4000, npsh_values = (60, 30, 14.5465, 12.5099), mode = "full_pump", zones = ("s1", "r1", "s2", "s3"), keep_all_data=True),
    ),
    "ss_resolved_medium_leakage": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_medium_symmetric_atm.def"),
        setup=dict(expr_overrides={"mfr_outlet_total_expr": "2342.1 [kg/s]"}),
        cavitation=dict(model="SS"),
        sweep=dict(),
    ),
    "ss_resolved_medium_temp_adjusted": dict(
        source=dict(mesh=MESH_DIR / "2005-203-3_resolved_medium_symmetric_atm.def"),
        setup=dict(expr_overrides={"mu_pump_expr": "0.00124 [kg/(m*s)]", "p_vap_expr": "1574 [Pa]"}, mu_pump=0.00124),
        cavitation=dict(model="SS", vaporization_pressure_value=1574),
        sweep=dict(),
    ),
    }

def run_one(name) -> bool:
    # Runs NPSH_sweep, returns True for completed run, False otherwise.
    run = RUNS[name]
    cfg = replace(DEFAULT, **run.get("sweep", {}))
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    solver = None
    print(f"Starting run: {name}", flush=True)

    try:
        solver = st.launch(PROF, cwd=str(out))
        solver.settings.file.batch_options.confirm_overwrite = False # Does not prompt before overwrite

        resume = st.find_resume(out)
        if resume:
            snapshot = out / "last_point_report-file.out"
            if snapshot.exists():
                shutil.copy(snapshot, out / REPORT)
            (out / "failed.json").unlink(missing_ok=True)
            points, data = resume
            print(f"Resuming from points\n {pd.DataFrame(points).to_string(index=False, float_format=lambda x: f"{x:.5g}")}", flush=True)
            solver.settings.file.read_case(file_name=str(out / f"{name}.cas.h5"))
            solver.settings.file.read_data(file_name=str(data))
            result = st.run_sweep(solver, out, cfg, points)
        else:
            for f in out.glob("report-file*.out"): # Delete previous report files
                f.unlink()
            (out / "settings.json").write_text(json.dumps({"name": name, **run}, indent=2, default=str))
            
            from_data = st.prepare_case(solver, run, out, cfg)
            if not from_data:
                st.run_warm_up(solver, cfg, iter_count=300)
            st.set_cavitation(solver, run["cavitation"])
            cur_case = out / f"{name}.cas.h5"
            st.save_case(solver, cur_case)
            result = st.run_sweep(solver, out, cfg)

        (out / "done.json").write_text(json.dumps({"time": time.ctime(), "points": result}, indent=2, default=str))
        return True

    except Exception as e:
        tb = traceback.format_exc()
        print(f"\n=== Run '{name}' failed ===\n{tb}", flush=True)
        (out / "failed.json").write_text(json.dumps({"time": time.ctime(), "error": repr(e), "trace": tb}, indent=2, default=str))
        return False
        
    finally:
        try:
            if solver is not None: solver.exit()
        except Exception:
            pass


def run_all(names=None):
    failed = []
    for name in names or RUNS:
        out = ROOT / name
        if (out / "done.json").exists():
            continue
        completed = run_one(name)
        if not completed:
            failed.append(name)
    if failed:
        sys.exit(f"Failed runs: {failed}")

if __name__ == "__main__":
    run_all(sys.argv[1:])