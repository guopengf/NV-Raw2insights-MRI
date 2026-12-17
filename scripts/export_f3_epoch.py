"""Export one epoch_NN.pt of the joint B8F_F3 run in its inference format (the run itself writes F3.pt only when it ends).
PYTHONPATH as in scripts/train_b8f_f3_full.sh:
  python scripts/export_f3_epoch.py <run dir with run.json> <epoch_NN.pt> <output.pt>"""
import json
import sys
from pathlib import Path

import torch

# Replace this folder on the path, as if started from experiments/geometry: scripts/models would shadow FlowMoDL's models.
sys.path[0] = str(Path(__file__).resolve().parents[1] / "experiments/geometry")
from f_joint import NAME, build  # noqa: E402
from f_model import FrozenFlow  # noqa: E402

run, source, output = map(Path, sys.argv[1:4])
if output.resolve().is_relative_to(run.resolve()) or output.exists():
    raise SystemExit("Write the export to a new file outside the run directory")
state = torch.load(source, map_location="cpu", weights_only=True)
if state["experiment"] != NAME:
    raise SystemExit(f"Not a {NAME} checkpoint: {source}")
joint, _, _ = build(json.loads((run / "run.json").read_text())["config"], NAME, torch.device("cpu"), initialize=False)
joint.load_state_dict(state["model"], strict=True)
bundle = FrozenFlow(joint.base, joint.head, "F3", joint.design).export(state["model_config"], state.get("step"))
bundle.update(training="joint_finetune", signature=state["signature"], epoch=state["epoch"], source=str(source))
output.parent.mkdir(parents=True, exist_ok=True)
torch.save(bundle, output)
print("EXPORTED", output, "epoch", state["epoch"], "tensors", len(bundle["model"]))
