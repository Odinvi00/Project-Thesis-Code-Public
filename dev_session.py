# %% 0 Setup
%load_ext autoreload
%autoreload 2

import sys, json, time
from pathlib import Path
from IPython.display import display
from dataclasses import replace
import fluent_case_setup as fcs
import sweep_tools as st

sys.path.insert(0, r"")
import sweep_tools as st

ROOT = Path(r"")
BASE_CASE = sorted(ROOT.glob("*.cas.h5"))[0]
BASE_DATA = sorted(ROOT.glob("*.dat.h5"))[0]
DEFAULT = st.SweepConfig()
out = ROOT / "test_session"
out.mkdir(exist_ok=True)


# %% 1 Launch Fluent
solver = st.launch(out, processor_count=12)
solver.settings.file.batch_options.confirm_overwrite = False # Does not prompt before overwrite

# %% Connect to local fluent


# %% Build case
MESH_PATH = Path(r"")
cfg = fcs.SetupConfig()
fcs.build_case(solver, cfg, out, MESH_PATH)

# %% 2 Read case and data
solver.settings.file.read_case(file_name=str(BASE_CASE))
solver.settings.file.read_data(file_name=str(BASE_DATA))

# %% 3 Set params and cavitation model
params = dict(cavitation=dict(model="SS"), sweep=dict(max_iter=50))
cfg = replace(DEFAULT, **params.get("sweep", {}))

print(st.cavitation_options(**params["cavitation"]))
st.set_cavitation(solver, params["cavitation"])

# %% 4 Save case before sweep
cur_case = out / "test_session.cas.h5"
st.save_case(solver, cur_case)

# %% 6 Run sweep
result = st.run_sweep(solver, out, cfg)

# %% 7 Create and print done.json
(out / "done.json").write_text(json.dumps({"time": time.ctime(), **result}))
print(json.loads(Path(out / "done.json").read_text()))

# %% 8 Exit solver
solver.exit()
# %% Test next_npsh()
