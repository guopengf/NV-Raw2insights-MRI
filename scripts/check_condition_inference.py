"""Self-check for scoring a Condition model (docs/4DFLOW_CONDITION.md) with experiments/paper. One GPU, PYTHONPATH
as in scripts/train_condition_scratch.sh:
  python scripts/check_condition_inference.py <snapshot .pt> <h5 root> <pipeline.json> <Train case id>
On windows of a Train case, the pipeline (raw files, Predictor "condition") returns what the model returns for the
window, geometry and descriptor that the training reader builds from the HDF5 store."""
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

# Replace this folder on the path, as if started from experiments/geometry: scripts/models would shadow FlowMoDL's models.
sys.path[0] = str(Path(__file__).resolve().parents[1] / "experiments/geometry")
from condition_flow import ConditionFlow  # noqa: E402
from windows import make_batch  # noqa: E402  (experiments/phase_cg)

from experiments.paper.common.case_data import FullCase, read_pipeline, select_cases  # noqa: E402
from experiments.paper.common.manifest import parse_params  # noqa: E402
from experiments.paper.common.safety import ROOT  # noqa: E402
from experiments.paper.predictor import Predictor  # noqa: E402

snapshot, h5_root, pipeline_file, case_id = sys.argv[1:5]
device = torch.device("cuda:0")
net = ConditionFlow.load(snapshot, device)
scored = Predictor({"paper": {"method": "condition"}}, device, snapshot)
print("MODEL", net.spec["stage"], "film" if net.film else "no film", scored.provenance, flush=True)
pipeline = read_pipeline(pipeline_file)
mapping = pipeline.get("source_mapping")
cases, guard = select_cases(ROOT / pipeline["manifest"], ["train"], [case_id], source_mapping=ROOT / mapping if mapping else None)
data = FullCase(cases[0], guard.directory(ROOT / pipeline["cache_root"]), guard)
_, nt, nc, nz, ny, nx = data.shape
mask, _ = data.fixed_mask(30, pipeline["mask"]["seed"])
rel = lambda a, b: float((a - b).norm() / b.norm())
store = Path(h5_root) / "cases" / f"{case_id}.h5"
with h5py.File(store, "r") as f:
    params = parse_params(f.attrs["params_csv"], store)
    venc = torch.tensor([float(v) for v in params["VENC"].split(";")])
    geom = dict(nt=nt, fov=[float(v) for v in params["FOV"].split(";")])
    for ts, xs in ((np.arange(6), nx // 2 - 4 + np.arange(8)), (nt - 6 + np.arange(6), nx - 8 + np.arange(8))):
        # the window as experiments/phase_cg/full_data.py h5_windows reads it
        lo, hi = int(xs[0]), int(xs[-1]) + 1
        block = f["coilmap"][lo:hi]
        maps = torch.from_numpy(np.ascontiguousarray((block[..., 0] + 1j * block[..., 1]).astype(np.complex64).transpose(1, 2, 3, 0)))
        maps = maps / torch.linalg.vector_norm(maps, dim=0, keepdim=True).clamp_min(1e-8)
        full = np.empty((4, len(ts), nc, len(xs), nz, ny), np.complex64)
        for i, t in enumerate(ts):
            block = f["hybrid/target"][int(t), lo:hi]
            full[:, i] = (block[..., 0] + 1j * block[..., 1]).transpose(1, 2, 0, 3, 4)
        win = dict(full=torch.from_numpy(full).permute(0, 2, 1, 4, 5, 3)[None].to(device), coils=maps[None].to(device),
                   venc=venc[None].to(device), roi=torch.zeros(1, nz, ny, len(xs), device=device),
                   masks=[dict(mask=torch.from_numpy(mask[ts]), R=30.0, method="gaussian")])
        ref = make_batch(win, 0)
        # the descriptor as train_scratch.Reader and ddp_data.to_batch build it
        descriptor = dict(mask=mask, ts=ts.tolist(), anatomy=case_id.split("_")[-1], family="gaussian",
                          spacing_xyz_mm=list(map(float, params["resolution"].split(";"))))
        with torch.no_grad():
            want, info = net(*ref["inputs"], ref["venc"], **geom, descriptor=descriptor, details=True)
        b = data.batch(ts, xs, 30, mask)
        b.update(scan=data.params, acquired=mask, case_id=case_id)
        got = torch.from_numpy(scored(b)).to(device).permute(0, 1, 2, 4, 5, 3)  # [n,e,t,x,z,y] -> [n,e,t,z,y,x]
        d_out = rel(got, want)
        error = rel(want, ref["target"])  # the model's own error, for proportion
        print(f"WINDOW t={ts[0]}..{ts[-1]} x={xs[0]}..{xs[-1]} output={d_out:.2e} model_error_to_truth={error:.3f} {info}", flush=True)
        assert d_out < 1e-2
print("CHECK_OK", case_id, data.shape)
