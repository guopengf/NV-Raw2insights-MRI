"""Keep backbone-only initialization distinct from exact experiment restoration."""

import torch
from trainer import make_net
from network import TemporalVelocity


def options(cfg, name):
    design = cfg["temporal"]
    opts = {**design["settings"], **design["variants"][name]}
    if (opts.get("D") or opts.get("E")) and opts["base"] != "B8F":
        raise ValueError("Temporal features require the B8F backbone")
    return opts


def load_teacher(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    paper = state.get("config", {}).get("paper", {})
    if paper.get("method", "flowmodl") != "flowmodl" or state.get(
        "experiment", "E0"
    ) not in {"E0", "continue"}:
        raise ValueError("Expected an original FlowMoDL checkpoint")
    raw = state.get("model", state.get("state_dict", state))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("No weights")
    for prefix in ("module.", "base."):
        if all(key.startswith(prefix) for key in raw):
            raw = {key[len(prefix) :]: v for key, v in raw.items()}
    expected = net.base.state_dict()
    if set(expected) != set(raw):
        raise ValueError(
            f"Backbone mismatch: missing={set(expected) - set(raw)}, extra={set(raw) - set(expected)}"
        )
    for k, v in raw.items():
        if (
            not torch.is_tensor(v)
            or v.shape != expected[k].shape
            or v.dtype != expected[k].dtype
            or not torch.isfinite(v).all()
        ):
            raise ValueError("Incompatible or nonfinite parameter " + k)
    if (
        state.get("encoding_layout", "reference,1,2,3;real_then_imag")
        != "reference,1,2,3;real_then_imag"
    ):
        raise ValueError("Incompatible encoding order")
    net.base.load_state_dict(raw, strict=True)
    return {
        "strict_keys": len(raw),
        "teacher_step": state.get("step"),
        "teacher_epoch_field": state.get("epoch"),
        "teacher_frames": paper.get("num_frames"),
        "teacher_x": paper.get("num_slices"),
        "explicit_layout": "encoding_layout" in state,
    }


def construct(cfg, name, device, initialize=True, teacher=None):
    opts = options(cfg, name)
    spec = dict(cfg["model"])
    spec["amp_bf16"] = (
        spec["amp_bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    )
    if opts.get("D") or opts.get("E"):
        net = TemporalVelocity(spec, opts)
    else:
        net, _, _ = make_net(cfg, opts["base"], device)
    if initialize and teacher is not None:
        print("Initialize backbone only", load_teacher(net, teacher))
    if (
        sum(p.numel() for p in net.base.parameters()) != 1289232
        or net.steps != 30
        or not all(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Unexpected FlowMoDL backbone, CG budget or frozen weights")
    if cfg["training"].get("freeze_backbone", False):
        # Downstream frozen cascades must still propagate gradients to earlier additions.
        net.base.requires_grad_(False)
        net.base.eval()
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    if not params:
        raise ValueError(f"{name} has no trainable additions with a frozen backbone")
    return net.to(device), dict(spec, temporal=opts), params


def restore(cfg, name, device, path, signature):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["experiment"] != name or state["signature"] != signature:
        raise ValueError("Incompatible experiment or run signature")
    net, meta, count = construct(cfg, name, device, False)
    if meta != state["model_config"]:
        raise ValueError("Incompatible inference settings")
    net.load_state_dict(state["model"], strict=True)
    return net.eval(), count
