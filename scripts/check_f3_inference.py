"""Self-check for scoring the joint B8F_F3 model with experiments/paper. One GPU, PYTHONPATH as in
scripts/train_b8f_f3_full.sh:
  python scripts/check_f3_inference.py <run dir> <epoch_NN.pt> <its export> <pipeline.json> <Train case id>
1. open_tiles gives every frame and slice once, from consecutive frames.
2. On windows of a Train case, experiments/paper builds from the raw files the model inputs that the training reader
   builds from the HDF5 store, and the exported model returns what the training-format model returns."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

# Replace this folder on the path, as if started from experiments/geometry: scripts/models would shadow FlowMoDL's models.
sys.path[0] = str(Path(__file__).resolve().parents[1] / "experiments/geometry")
from f_joint import NAME, build  # noqa: E402
from windows import make_batch  # noqa: E402  (experiments/phase_cg)

from experiments.paper.common.case_data import FullCase, read_pipeline, select_cases  # noqa: E402
from experiments.paper.common.manifest import parse_params  # noqa: E402
from experiments.paper.common.safety import ROOT  # noqa: E402
from experiments.paper.infer import open_tiles  # noqa: E402
from experiments.paper.predictor import Predictor  # noqa: E402

for nt in (3, 6, 13, 20, 25):
    for nx in (5, 8, 21):
        seen = np.zeros((nt, nx), int)
        for w in open_tiles(nt, nx, 6, 8):
            assert (np.diff(w.frames) == 1).all() and w.frames[0] >= 0 and w.frames[-1] < nt, (nt, nx)
            seen[np.ix_(w.frames[w.emit_t], w.slices[w.emit_x])] += 1
        assert (seen == 1).all(), (nt, nx)
print("TILES_OK", flush=True)

run, epoch_file, exported, pipeline_file, case_id = sys.argv[1:6]
device = torch.device("cuda:0")
spec = json.loads((Path(run) / "run.json").read_text())
state = torch.load(epoch_file, map_location="cpu", weights_only=True)
print("EPOCH_FILE", {k: (v if not isinstance(v, dict) else f"dict[{len(v)}]") for k, v in state.items()}, flush=True)
joint, _, _ = build(spec["config"], NAME, device, initialize=False)
joint.load_state_dict(state["model"], strict=True)
joint.eval()
frozen = Predictor({"paper": {"method": "b8f_f3"}}, device, exported)
pipeline = read_pipeline(pipeline_file)
mapping = pipeline.get("source_mapping")
cases, guard = select_cases(ROOT / pipeline["manifest"], ["train"], [case_id], source_mapping=ROOT / mapping if mapping else None)
data = FullCase(cases[0], guard.directory(ROOT / pipeline["cache_root"]), guard)
_, nt, nc, nz, ny, nx = data.shape
mask, _ = data.fixed_mask(30, pipeline["mask"]["seed"])
fov = [float(v) for v in data.params["FOV"].split(";")]
rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
store = Path(spec["h5_root"]) / "cases" / f"{case_id}.h5"
with h5py.File(store, "r") as f:
    assert f["hybrid/target"].shape[:2] == (nt, nx), (f["hybrid/target"].shape, data.shape)
    venc = torch.tensor([float(v) for v in parse_params(f.attrs["params_csv"], store)["VENC"].split(";")])
    for ts, xs in ((np.arange(6), nx // 2 - 4 + np.arange(8)), (nt - 6 + np.arange(6), nx - 8 + np.arange(8)),
                   ((nt - 6) // 2 + np.arange(6), np.arange(8))):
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
        y, m, c, r = ref["inputs"]
        b = data.batch(ts, xs, 30, mask)
        b["scan"] = data.params
        d_in = rel(b["kspace"].permute(0, 1, 3, 2, 5, 6, 4).to(device), y)
        d_coil = rel(b["coils"].permute(0, 1, 3, 4, 2).to(device), c)
        d_scale = abs(float(b["scale"]) / float(ref["scale"]) - 1)
        with torch.no_grad():
            want = joint(y, m, c, r, ref["venc"], dict(nt=nt, fov=fov), step=0)[0][-1]
        got = torch.from_numpy(frozen(b)).to(device).permute(0, 1, 2, 4, 5, 3)  # [n,e,t,x,z,y] -> [n,e,t,z,y,x]
        d_out = float((got - want).norm() / want.norm())
        error = float((want - ref["target"]).norm() / ref["target"].norm())  # the model's own error, for proportion
        print(f"WINDOW t={ts[0]}..{ts[-1]} x={xs[0]}..{xs[-1]} input={d_in:.2e} coils={d_coil:.2e} scale={d_scale:.2e} "
              f"output={d_out:.2e} model_error_to_truth={error:.3f} venc={venc.tolist()}", flush=True)
        assert max(d_in, d_coil) < 1e-3 and d_scale < 1e-4 and d_out < 1e-2
print("CHECK_OK", case_id, data.shape)
