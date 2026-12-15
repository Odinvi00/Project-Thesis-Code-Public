import pandas as pd
import ansys.fluent.core as pyfluent
import json, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import copy


@dataclass
class SetupConfig:
    pump_rpm: int = -710 # clockwise relative to z axis
    viscous_model: str = "k-omega"
    k_omega_model: str = "sst"
    k_epsilon_model: str = ""
    mu_pump: float = 0.00096

    expr_overrides: dict[str, str] = field(default_factory=dict)

    named_expressions: dict[str, str] = field(default_factory=lambda: dict(
        npsh_target_expr = "60 [m]",
        g_const_expr = "9.81 [m/s^2]",
        mfr_outlet_total_expr = "2281.1 [kg/s]",
        mu_pump_expr = "0.00096 [kg/(m*s)]",
        p_vap_expr = "3540 [Pa]",
        pump_rpm_expr = "-710 [rev/min]",
        rho_pump_expr = "1024 [kg/m^3]",
        n_passages_expr = "7",
        mfr_outlet_passage_expr = "mfr_outlet_total_expr/n_passages_expr",
        p_inlet_expr = "npsh_target_expr*(rho_pump_expr*g_const_expr)+p_vap_expr",
        npshi_expr = "(po_inlet-blade_pressure_minimum)/(rho_pump_expr*g_const_expr)",
        blade_r1_expr = "Minimum(RadialCoordinate, ['r1-blade'])",
        blade_r2_expr = "Maximum(RadialCoordinate, ['r1-blade'])",
        blade_dtheta_expr = "Maximum(AngularCoordinate, ['r1-blade']) - Minimum(AngularCoordinate, ['r1-blade'])",
        blade_dz_expr = "Maximum(z, ['r1-blade']) - Minimum(z, ['r1-blade'])",
        blade_chord_expr = "sqrt(blade_r1_expr**2 + blade_r2_expr**2 - 2*blade_r1_expr*blade_r2_expr*cos(blade_dtheta_expr) + blade_dz_expr**2)",
        pressureHeadExpr = "(po_outlet-po_inlet)/(rho_pump_expr*g_const_expr)", # Output expression in snake case due to Fluent report definition bug
        npshExpr = "(po_inlet-p_vap_expr)/(rho_pump_expr*g_const_expr)",
        impellerReExpr = "rho_pump_expr*abs(pump_rpm_expr)*impeller_max_blade_radius*blade_chord_expr/mu_pump_expr * 1 [rad^-1]"
    ))

    report_definitions: dict[str, dict[str, dict[str, Any]]] = field(default_factory=lambda: {
        "surface": {
            "blade_pressure_minimum": {
                "report_type": "surface-facetmin",
                "field": "pressure",
                "surface_names": ["r1-blade"]
            },
            "impeller_max_blade_radius": {
                "report_type": "surface-facetmax",
                "field": "radial-coordinate",
                "surface_names": ["r1-blade"]
            },
            "mfr_outlet": {
                "report_type": "surface-massflowrate",
                "surface_names": ["r1-outlet"]
            },
            "po_inlet": {
                "report_type": "surface-massavg",
                "field": "total-pressure",
                "surface_names": ["s1-inlet"]
            },
            "po_outlet": {
                "report_type": "surface-massavg",
                "field": "total-pressure",
                "surface_names": ["r1-outlet"]
            }
        },
        "volume": {
            "vapor_fraction_impeller": {
                "report_type": "volume-average",
                "field": "vapor-vof",
                "cell_zones": "r1"                
            }
        },
        "single_valued_expression": {
            "pressure_head": {
                "definition": "pressureHeadExpr"
            },
            "npsh": {
                "definition": "npshExpr"
            },
            "impeller_re": {
                "definition": "impellerReExpr"
            }
        }
    })

    discretization_scheme: dict[str, str] = field(default_factory=lambda: dict(
        pressure = "presto!",
        mom = "second-order-upwind",
        mp = "quick",
        k = "second-order-upwind",
        omega = "second-order-upwind"
    ))

    explicit_pressure_under_relaxation: float = 0.5
    explicit_momentum_under_relaxation: float = 0.5
    pseudo_time_explicit_relaxation_factors: dict[str, float] = field(default_factory=lambda: {
        "density": 1,
        "body-force": 1,
        "mp": 0.5,
        "k": 0.75,
        "omega": 0.75,
        "turb-viscosity": 1
    })


@dataclass
class FullPumpConfig(SetupConfig):
    named_expressions: dict[str, str] = field(
        default_factory=lambda: {
            **SetupConfig().named_expressions,
            "n_passages_expr": "1",
        }
    )

    def _report_defs_360() -> dict:
        d = copy.deepcopy(SetupConfig().report_definitions)
        d["surface"]["mfr_outlet"]["surface_names"] = ["s3-outlet"]
        d["surface"]["po_outlet"]["surface_names"] = ["s3-outlet"]
        return d

    report_definitions: dict[str, dict[str, dict[str, Any]]] = field(
        default_factory=_report_defs_360,
    )






# ---------------------------------------------------------------------------
# 0. Mesh
# ---------------------------------------------------------------------------
def read_cfx_mesh(solver, mesh_path):
    imp = solver.settings.file.import_
    imp.create_zones_from_ccl = True
    imp.read(file_type = 'cfx-definition', file_name = str(mesh_path))

def make_periodics(solver, mode):
    if mode == "single_passage":
        solver.tui.mesh.modify_zones.create_periodic_interface("auto", "impeller-periodic", 7, 8, "yes", "no", "no", "yes", "yes")
        solver.tui.mesh.modify_zones.create_periodic_interface("auto", "inblock-periodic", 14, 15, "yes", "no", "no", "yes", "yes")

def make_mesh_interfaces(solver, mode):
    mi = solver.settings.setup.mesh_interfaces
    mi.interface.create(name="intf", zones=["r1-to-s1-side-1", "r1-to-s1-side-2"], matching=True)
    if mode == "full_pump":
        mi.interface.create(name="intf2", zones=["s2-to-r1-side-1", "s2-to-r1-side-2"], matching=True)
        mi.interface.create(name="intf3", zones=["s3-to-s2-side-1", "s3-to-s2-side-2"], matching=True)
    


# ---------------------------------------------------------------------------
# 1. General and operating conditions
# ---------------------------------------------------------------------------
def set_general(solver):
    general = solver.settings.setup.general
    general.solver.type = 'pressure-based'
    general.solver.velocity_formulation = 'absolute'
    general.solver.time = 'steady'

    general.operating_conditions.gravity.enable = False
    general.operating_conditions.operating_pressure = 0
    solver.settings.setup.general.units.set_units(quantity="angular-velocity", units_name="rev/min")
    
    solver.settings.setup.reference_values.zone = "r1"

# ---------------------------------------------------------------------------
# 2. Materials
# ---------------------------------------------------------------------------
def set_materials(solver, cfg):
    db = solver.settings.setup.materials.database
    db.database_type = 'granta-mds'
    db.copy_materials(type="fluid", form=True, names=["water-vapor-gas", "water-salt"])

    ws = solver.settings.setup.materials.fluid["water-salt"]
    ws.viscosity.value = cfg.mu_pump


# ---------------------------------------------------------------------------
# 3. Viscous model
# ---------------------------------------------------------------------------
def set_viscous(solver, cfg):
    viscous = solver.settings.setup.models.viscous
    viscous.model = cfg.viscous_model
    if cfg.viscous_model == "k-omega":
        viscous.k_omega_model = cfg.k_omega_model
    elif cfg.viscous_model == "k-epsilon":
        viscous.k_epsilon_model = cfg.k_epsilon_model

    viscous.options.curvature_correction.enabled = False
    if viscous.options.curvature_correction.enabled():
        viscous.options.curvature_correction.ccurv = 1.5
    viscous.options.production_kato_launder_enabled = True

# ---------------------------------------------------------------------------
# 4. Multiphase model
# ---------------------------------------------------------------------------
def set_multiphase(solver):
    mp = solver.settings.setup.models.multiphase
    mp.model = "mixture"
    mp.number_of_phases.number_of_eulerian_phases = 2
    mp.mixture_parameters.slip_velocity_on = False

    mp.phases.rename("phase-1", "liquid")
    mp.phases.rename("phase-2", "vapor")
    mp.phases["liquid"].material = "water-salt"
    mp.phases["vapor"].material = "water-vapor-gas"

    mt = mp.phase_interaction.mass_transfer_list
    mt.resize(1)
    m = mt[0]
    m.mt_from_phase = "liquid"
    m.mt_to_phase = "vapor"
    m.mt_method = "cavitation"


# ---------------------------------------------------------------------------
# 5. Named expressions
# ---------------------------------------------------------------------------
def set_named_expressions(solver, cfg):
    exprs = {**cfg.named_expressions, **cfg.expr_overrides}
    ne = solver.settings.setup.named_expressions
    for name, definition in exprs.items():
        if name not in ne.get_object_names():
            ne.create(name)
        ne[name].definition = definition

# ---------------------------------------------------------------------------
# 6. Cell zone conditions
# ---------------------------------------------------------------------------
def set_cell_zones(solver, mode):
    cz = solver.settings.setup.cell_zone_conditions
    r1 = cz.fluid["r1"].phase["mixture"]
    r1.reference_frame.reference_frame_axis_origin = [0, 0, 0]
    r1.reference_frame.reference_frame_axis_direction = [0, 0, 1]
    r1.reference_frame.frame_motion = True
    r1.reference_frame.mrf_omega.value = "pump_rpm_expr"

    s1 = cz.fluid["s1"].phase["mixture"]
    s1.reference_frame.frame_motion = False

    if mode == "full_pump":
        s2 = cz.fluid["s2"].phase["mixture"]
        s2.reference_frame.frame_motion = False
        s3 = cz.fluid["s3"].phase["mixture"]
        s3.reference_frame.frame_motion = False

# ---------------------------------------------------------------------------
# 7. Boundary conditions
# ---------------------------------------------------------------------------
def set_boundaries(solver, mode):
    bc = solver.settings.setup.boundary_conditions
    bc.set_zone_type(zone_list=["s1-inlet"], new_type="pressure-inlet")
    if mode == "single_passage":
        bc.set_zone_type(zone_list=["r1-outlet"], new_type="mass-flow-outlet")
    elif mode == "full_pump":
        bc.set_zone_type(zone_list=["s3-outlet"], new_type="mass-flow-outlet")

    inlet = bc.pressure_inlet["s1-inlet"].phase["mixture"].momentum
    inlet.gauge_total_pressure = "p_inlet_expr"
    inlet.supersonic_or_initial_gauge_pressure = "p_inlet_expr * 0.98"

    if mode == "single_passage":
        outlet = bc.mass_flow_outlet["r1-outlet"]
    elif mode == "full_pump":
        outlet = bc.mass_flow_outlet["s3-outlet"]

    outlet.phase["liquid"].momentum.mass_flow_rate = "mfr_outlet_passage_expr"

# ---------------------------------------------------------------------------
# 8. Report definitions
# ---------------------------------------------------------------------------
def set_report_definitions(solver, cfg):
    rd = solver.settings.solution.report_definitions

    for kind, definitions in cfg.report_definitions.items():
        container = getattr(rd, kind)
        for name, settings in definitions.items():
            if name not in container.get_object_names():
                container.create(name)
            obj = container[name]
            for setting, value in settings.items():
                setattr(obj, setting, value)

# ---------------------------------------------------------------------------
# 9. Monitors
# ---------------------------------------------------------------------------
def set_monitors(solver):
    mo = solver.settings.solution.monitor
    mo.report_files.create("report-file")
    rf = mo.report_files["report-file"]
    rf.file_name = "report-file.out"
    rf.frequency = 1
    rf.report_defs = ["npsh", "po_inlet", "pressure_head", "vapor_fraction_impeller"]
    rf.print = True
    for name in mo.residual.equations.get_object_names():
        mo.residual.equations[name].check_convergence = False # Turn off default convergence checking

    cc = mo.convergence_conditions
    cc.convergence_reports.create("report-convergence-h")
    rch = cc.convergence_reports["report-convergence-h"]
    rch.previous_values_to_consider = 100
    rch.initial_values_to_ignore = 200
    rch.stop_criterion = 0.001
    rch.report_defs = "pressure_head"
    cc.frequency = 1
    cc.condition = "any-condition-is-met"

# ---------------------------------------------------------------------------
# 10. Solution methods
# ---------------------------------------------------------------------------
def set_methods(solver, cfg):
    me = solver.settings.solution.methods
    me.p_v_coupling.flow_scheme = "Coupled"
    me.spatial_discretization.gradient_scheme = "least-square-cell-based"
    ds = me.spatial_discretization.discretization_scheme
    for setting, value in cfg.discretization_scheme.items():
        ds[setting] = value
    me.pseudo_time_method.formulation.coupled_solver = "global-time-step"
    hotr = me.high_order_term_relaxation
    hotr.enable = True
    hotr.relaxation_factor = 0.25
    hotr.select_variables = "flow-variables"

# ---------------------------------------------------------------------------
# 11. Solution controls
# ---------------------------------------------------------------------------
def set_controls(solver, cfg):
    controls = solver.settings.solution.controls
    pv = controls.p_v_controls
    pv.explicit_pressure_under_relaxation = cfg.explicit_pressure_under_relaxation
    pv.explicit_momentum_under_relaxation = cfg.explicit_momentum_under_relaxation
    rf = controls.pseudo_time_explicit_relaxation_factor.global_dt_pseudo_relax
    for setting, value in cfg.pseudo_time_explicit_relaxation_factors.items():
        rf[setting] = value

# ---------------------------------------------------------------------------
# 12. Initialization settings
# ---------------------------------------------------------------------------
def set_initialization(solver):
    i = solver.settings.solution.initialization
    i.initialization_type = "hybrid"

    #i.reference_frame = "absolute"
    #i.compute_defaults()
    #print(f"Initialization defaults:\n{i.defaults()}")

    i.hybrid_init_options.general_settings.iter_count = 10
    i.hybrid_init_options.general_settings.initialization_options.initial_pressure = True

# ---------------------------------------------------------------------------
# 13. Run calculation settings
# ---------------------------------------------------------------------------
def set_run_calculation(solver):
    rc = solver.settings.solution.run_calculation
    pt = rc.pseudo_time_settings.time_step_method
    pt.time_step_method = "automatic"
    pt.time_step_size_scale_factor = 1
    pt.length_scale_methods = "conservative"
    rc.parameters.iter_count = 2000

# ---------------------------------------------------------------------------
# 14. Initialize
# ---------------------------------------------------------------------------
def initialize(solver):
    solver.settings.solution.initialization.initialize()

# ---------------------------------------------------------------------------
# 15. Graphics
# ---------------------------------------------------------------------------
def set_graphics(solver):
    g = solver.settings.results.graphics

    g.views.display_states.create("state-back")
    sb = g.views.display_states["state-back"]
    sb.view_name = "back"

    g.contour.create("contour-vapor-fraction")
    cvf = g.contour["contour-vapor-fraction"]
    cvf.field = "vapor-vof"
    cvf.surfaces_list = ["r1-blade"]
    cvf.range_options.auto_range = False
    cvf.range_options.minimum = 0
    cvf.range_options.maximum = 1
    cvf.display_state_name = "state-back"

# ---------------------------------------------------------------------------
# 16. Verify and save
# ---------------------------------------------------------------------------
DUMP_BRANCHES = ("setup", "solution")

def dump_settings(solver, path):
    state = {branch: getattr(solver.settings, branch)() for branch in DUMP_BRANCHES}
    path.write_text(json.dumps(state, indent=2, default=str))
    return state

def diff(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            diff(a.get(key), b.get(key), f"{path}/{key}", out)
    elif a != b:
        out.append(f"{path}: {a!r} -> {b!r}")
    return out

def verify_case(solver, reference_state_file, ignore = ()):
    reference = json.loads(reference_state_file.read_text())
    current = json.loads(json.dumps(
        {b: getattr(solver.settings, b)() for b in DUMP_BRANCHES}, default=str))
    differences = [d for d in diff(reference, current)
                   if not any(part in d for part in ignore)]
    for d in differences:
        print(d)
    return differences

def save_base_case(solver, path):
    solver.settings.file.write(file_type="case", file_name=str(path))


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def step_print_format(step):
    print(f"""# ---------------------------------------------------------------------------
# {step}
# ---------------------------------------------------------------------------""", flush=True)

def build_case(solver, cfg, out, mesh_path, mode="single_passage"):
    step_print_format("0. Mesh")
    read_cfx_mesh(solver, mesh_path)
    make_periodics(solver, mode)
    make_mesh_interfaces(solver, mode)

    step_print_format("1. General and operating conditions")
    set_general(solver)

    step_print_format("2. Materials")
    set_materials(solver, cfg)

    step_print_format("3. Viscous model")
    set_viscous(solver, cfg)

    step_print_format("4. Multiphase model")
    set_multiphase(solver)

    step_print_format("5. Named expressions")
    set_named_expressions(solver, cfg)

    step_print_format("6. Cell zone conditions")
    set_cell_zones(solver, mode)

    step_print_format("7. Boundary conditions")
    set_boundaries(solver, mode)

    step_print_format("8. Report definitions")
    set_report_definitions(solver, cfg)

    step_print_format("9. Monitors")
    set_monitors(solver)

    step_print_format("10. Solution methods")
    set_methods(solver, cfg)

    step_print_format("11. Solution controls")
    set_controls(solver, cfg)

    step_print_format("12. Initialization settings")
    set_initialization(solver)

    step_print_format("13. Run calculation settings")
    set_run_calculation(solver)

    step_print_format("14. Initialize")
    initialize(solver)

    step_print_format("15. Graphics")
    set_graphics(solver)

    step_print_format("16. Verify and save")
    #REFERENCE_STATE_FILE = Path(r"D:\odinvi\Prelude_21_Python_NPSH_sweep\reference_state.json")
    #verify_case(solver, REFERENCE_STATE_FILE, ignore = ())
    save_base_case(solver, out / "base_case.cas.h5")

    step_print_format("Case setup completed!")