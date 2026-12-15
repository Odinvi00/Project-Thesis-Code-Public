# Imports
import sys, json, time
from pathlib import Path
from IPython.display import display
from dataclasses import replace
import fluent_case_setup as fcs
import sweep_tools as st
import ansys.fluent.core as pyfluent
from dataclasses import dataclass, field
from typing import Any
import numpy as np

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


# Set dir load case/data
case_names = [
    "ss_resolved_coarse_symmetric_atm",
    "ss_resolved_medium_symmetric_atm",
    "ss_resolved_fine_symmetric_atm",
    "ss_resolved_medium_symmetric_atmv2",
    "ss_resolved_medium_symmetric_atm_fine_plane",
    "zgb_resolved_fine_symmetric_atm",
    "ss_resolved_medium_leakage",
    "ss_resolved_medium_temp_adjusted",
]

PROF = st.machine_profile()  
ROOT = Path(r"")




for case_name in case_names:
    # Launch fluent
    case_dir = ROOT / case_name
    out = ROOT / (case_name+"_post_process")
    out.mkdir(exist_ok=True)

    if (out / "post_process.cas.h5").exists():
        continue

    solver = st.launch(PROF)
    try:
        rj = case_dir / "result.json"
        points = json.loads(rj.read_text()).get("points", [])

        with open(out / "post_process_transcript.txt", "a") as f:
            f.write(f"{case_name} Post Processing:\n\n")

        case_file = list(case_dir.glob(f"{case_name}.cas.h5"))[0]
        solver.settings.file.read_case(file_name=str(case_file))

        data_paths = []
        npsh_values = []
        for i, point in enumerate(points):
            if i == 0:
                data_paths.append(case_dir / (f"npsh_{point['npsh']:.2f}.dat.h5"))
                npsh_values.append(f"{point["npsh"]:.2f}")
            if point["drop"] >= 0.03:
                data_paths.append(case_dir / (f"npsh_{points[i-1]['npsh']:.2f}.dat.h5"))
                npsh_values.append(f"{points[i-1]["npsh"]:.2f}")
                data_paths.append(case_dir / (f"npsh_{point['npsh']:.2f}.dat.h5"))
                npsh_values.append(f"{point["npsh"]:.2f}")
                break

        solver.settings.file.read_data(file_name=str(data_paths[0]))
        # mesh info
        # 	mesh size info
        # 	evaluate mesh
        # 	process printout to just necessary values
        mesh = solver.settings.mesh
        solver.settings.file.start_transcript(file_name = str(out / 'mesh_check.txt'))
        mesh.size_info()
        mesh.quality()
        solver.settings.file.stop_transcript()
        out_str_mesh = "Mesh info:\n" + Path(out / 'mesh_check.txt').read_text() + "\n"

        with open(out / "post_process_transcript.txt", "a") as f:
            f.write(out_str_mesh)

        # Create turbo topology
        solver.execute_tui('/define/turbo-model/turbo-topology/define-topology "impeller-topo" "r1-hub" () "r1-shroud" () "r1-to-s1-side-2" () "r1-outlet" () "r1-blade" () "impeller-periodic" "r1-to-r1-periodic-1-side-2" () ')

        # Graphics setup
        # Disable background grid/shadows and set white background for nice white figure backgrounds
        # 	Display state
        # 	Front faces transparent enable -> hides faces with normals away from the screen
        graphics = solver.settings.results.graphics

        if graphics.picture.use_window_resolution.is_active():
            graphics.picture.use_window_resolution = False

        graphics.picture.x_resolution = 1920
        graphics.picture.y_resolution = 1080

        views = solver.settings.results.graphics.views
        views.restore_view(view_name="back")
        views.auto_scale()
        views.camera.zoom(factor=0.75)
        views.save_view(view_name = "back_zoomed")


        back_view = graphics.views.display_states["state-back"]
        back_view.view_name = "back_zoomed"
        back_view.front_faces_transparent = "enable"
        back_view.projection = "perspective"
        back_view.axes = "disable"
        back_view.ruler = "disable"
        back_view.title = "disable"
        back_view.boundary_marker = "enable"
        back_view.headlights = "on"
        back_view.static_shadows = "disable"
        back_view.dynamic_shadows = "disable"
        back_view.anti_aliasing = "enable"
        back_view.reflections = "disable"

        graphics.views.display_states.make_a_copy(from_="state-back", to="state-vapor-cloud")
        vapor_cloud_view = graphics.views.display_states["state-vapor-cloud"]
        vapor_cloud_view.front_faces_transparent = "disable"

        graphics.picture.x_resolution = 1920
        graphics.picture.y_resolution = 1080

        # Set up yplus contour
        graphics.contour.create("contour-yplus")
        c_yplus = graphics.contour["contour-yplus"]
        c_yplus.display_state_name = "state-back"
        c_yplus.field = 'y-plus'
        c_yplus.surfaces_list = ["r1-blade"]
        c_yplus.color_map.color = "sequential-viridis"
        c_yplus.color_map.format = "%0.2f"
        c_yplus.color_map.title_elements = "none"
        c_yplus.range_options.auto_range = False
        c_yplus.range_options.minimum = 0
        c_yplus.range_options.maximum = 5

        # Set up blade loading plots
        surfaces_iso = solver.settings.results.surfaces.iso_surface
        blade_loading_plots = []
        for span_level in [0.5, 0.6, 0.7, 0.8, 0.9]:
            surf_name = f"iso-blade-span-{span_level}"
            surfaces_iso.create(surf_name)
            curve = surfaces_iso[surf_name]
            curve.field = "spanwise-coordinate"
            curve.surfaces = ["r1-blade"]
            curve.iso_values = [span_level]

            plot_name = f"blade-loading-{span_level}"
            xy_plot = solver.settings.results.plot.xy_plot
            xy_plot.create(plot_name)
            plot = xy_plot[plot_name]
            plot.x_axis_data.option = 'Field Function'
            plot.y_axis_data.option = 'Field Function'
            plot.x_axis_data.x_axis_function = "meridional-coordinate"
            plot.y_axis_data.y_axis_function = "pressure"
            plot.surfaces_list = [surf_name]
            blade_loading_plots.append(plot)
            
        # set-up iso-clip blade
        surfaces_clip = solver.settings.results.surfaces.iso_clip
        surfaces_clip.create("blade-clip")
        clip_surface = surfaces_clip["blade-clip"]
        clip_surface.field = "meridional-coordinate"
        clip_surface.surfaces = ["r1-blade"]
        clip_surface.range.minimum = 0
        clip_surface.range.maximum = 0.78
        xy_plot.create("blade-yplus")
        yplus_plot = xy_plot["blade-yplus"]
        yplus_plot.x_axis_data.option = 'Field Function'
        yplus_plot.y_axis_data.option = 'Field Function'
        yplus_plot.x_axis_data.x_axis_function = "face-area-magnitude"
        yplus_plot.y_axis_data.y_axis_function = "y-plus"
        yplus_plot.option.node_values = False
        yplus_plot.surfaces_list = ["blade-clip"]

        # set up surface reports

        @dataclass
        class ReportConfig:
            report_definitions: dict[str, dict[str, dict[str, Any]]] = field(default_factory=lambda: {
                "surface": {
                    "hub_min_yplus": {
                        "report_type": "surface-facetmin",
                        "field": "y-plus",
                        "surface_names": ["r1-hub"]
                    },
                    "hub_max_yplus": {
                        "report_type": "surface-facetmax",
                        "field": "y-plus",
                        "surface_names": ["r1-hub"]
                    },
                    "hub_mean_yplus": {
                        "report_type": "surface-areaavg",
                        "field": "y-plus",
                        "surface_names": ["r1-hub"]
                    },
                    "shroud_min_yplus": {
                        "report_type": "surface-facetmin",
                        "field": "y-plus",
                        "surface_names": ["r1-shroud"]
                    },
                    "shroud_max_yplus": {
                        "report_type": "surface-facetmax",
                        "field": "y-plus",
                        "surface_names": ["r1-shroud"]
                    },
                    "shroud_mean_yplus": {
                        "report_type": "surface-areaavg",
                        "field": "y-plus",
                        "surface_names": ["r1-shroud"]
                    },
                },
            })

        fcs.set_report_definitions(solver, ReportConfig())
        
        


        for data_path, npsh in zip(data_paths, npsh_values):
            # Read data
            if data_path != data_paths[0]:
                solver.settings.file.read_data(file_name=str(data_path))

            # Write turbo post report
            solver.execute_tui(f'/turbo-post/write-report {str(out / f"npsh_{npsh}_turbo_rep.txt").replace("\\", "/")} impeller-topo mass-weighted compression ')
            out_str_turbo = "Turbo report:\n" + Path(out / f"npsh_{npsh}_turbo_rep.txt").read_text() + "\n"

            # y+ contour of the blade
            # 	back view, same as vapor fraction plots
            graphics.picture.x_resolution = 1920
            graphics.picture.y_resolution = 1080
            c_yplus.display()
            views.restore_view(view_name="back")
            views.auto_scale()
            views.camera.zoom(factor=0.75)
            graphics.picture.save_picture(file_name=str(out / f"npsh_{npsh}_yplus_contour.png"))

            
            # 3D surface of cavity close to npsh3
            # 	Script needs to find the right case, (from results.json is probably best)
            # 	Report npsh value and drop
            # 	load data
            # 	make contour
            cell_registers = solver.settings.solution.cell_registers
            cell_registers.create("vapor_cloud")
            vapor_cloud = cell_registers["vapor_cloud"]
            vapor_cloud.type.option = "field-value"
            fv_settings = vapor_cloud.type.field_value
            fv_settings.field = "vapor-vof"
            fv_settings.option.option = "more-than"
            fv_settings.option.more_than = 0.5
            vapor_cloud.display_options.draw_mesh = True
            vapor_cloud.display_options.marker = False
            vapor_cloud.display_options.wireframe = True
            vapor_cloud.display_options.filled = True
            graphics.display.surface_mesh(surface_names=["r1-blade"])
            vapor_cloud.display()
            views.restore_view(view_name="back")
            views.auto_scale()
            views.camera.zoom(factor=0.75)
            graphics.views.display_states.apply(state_name="state-vapor-cloud")
            graphics.picture.save_picture(file_name=str(out / f"npsh_{npsh}_vapor_cloud.png"))
            cell_registers.delete("vapor_cloud")
            
            # Blade loading
            # 	blade curve at spanwise height 0.5, 0.6, 0.7, 0.8, 0.9
            # 	xy-plot, static pressure agains merdional coordinate
            # 	One for each iso-curve, write to file "[case_name]_[npsh]_blade_loading_[span].xy"
            for plot in blade_loading_plots:
                plot.display()
                span_level = plot.surfaces_list()[0][-3:]
                plot.write_to_file(file_name=str(out / f"npsh_{npsh}_blade_loading_{span_level}.xy"))

            # reports iso-clip meridional < 0.79 to clip trailing edge
            # 	blade min y+
            # 	blade area weight avg y+
            # 	blade max y+
            # 	hub min y+
            # 	hub area weight avg y+
            # 	hub max y+
            # 	shroud min y+
            # 	shroud area weight avg y+
            # 	shroud max y+
            yplus_plot.write_to_file(file_name=str(out / f"npsh_{npsh}_blade_clip_y_plus.xy"))
            report_definitions = solver.settings.solution.report_definitions
            report_names = report_definitions.surface.get_object_names()
            report_vals = report_definitions.compute(report_defs=report_names)
            report_vals_string = "\n".join(str(d) for d in report_vals) + "\n"
            A, yp = read_xy(out / f"npsh_{npsh}_blade_clip_y_plus.xy")
            blade_yp_avg = np.sum(A * yp) / np.sum(A)
            blade_yp_string = f"blade_min_yplus = {yp.min()}\nblade_max_yplus = {yp.max()}\nblade_mean_yplus = {blade_yp_avg}\n"
            out_string_report = "y plus reports:\n"+report_vals_string+blade_yp_string+"\n"

            with open(out / "post_process_transcript.txt", "a") as f:
                f.write(f"{data_path}\n")
                f.write(out_str_turbo)
                f.write(out_string_report)
        
        st.save_case(solver, out / "post_process.cas.h5")

    finally:
        solver.exit()
