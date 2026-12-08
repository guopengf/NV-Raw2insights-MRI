"""Critical data safety, split and measurement tests for the isolated package."""

import csv
import json
from pathlib import Path

import pytest
import torch

from .common.data import sense_adjoint, sense_forward
from .common.manifest import read_manifest, validate_train_index
from .common.safety import OutputGuard
from .generate_configs import configuration


def test_protected_symlink_output_is_rejected(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    link = tmp_path / "innocent_link"
    link.symlink_to(raw, target_is_directory=True)
    with pytest.raises(ValueError, match="read-only"):
        OutputGuard([raw]).check(link / "new_cache.npy")
    assert not (raw / "new_cache.npy").exists()


def test_wandb_is_off_by_default_and_resumed_segments_continue_one_run(tmp_path, monkeypatch):
    from .common.execution import tracker
    cfg = {"paper": {"name": "tracker_test"}}
    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert tracker(cfg, tmp_path, OutputGuard()) is None and not (tmp_path / "wandb_run_id").exists()
    monkeypatch.setenv("WANDB_MODE", "offline")
    ids = []
    for _ in range(2):
        run = tracker(cfg, tmp_path, OutputGuard())
        ids.append(run.id)
        run.log({"train/loss": 1.0}, step=3)
        run.finish()
    assert ids[0] == ids[1] == (tmp_path / "wandb_run_id").read_text()


def test_cg_data_consistency_recovers_a_sampled_image_and_trains_its_weight():
    import sys
    from .common.safety import ROOT
    sys.path.insert(0, str(ROOT / "scripts"))
    from models.restormer.restormer import cg_data_consistency
    from monai.data.fft_utils import fftn_centered, ifftn_centered
    from utils import sensitivity_map_expand, sensitivity_map_reduce

    torch.manual_seed(2026)
    sens = torch.randn(2, 4, 12, 10, 2, dtype=torch.float64)
    sens = sens / sens.square().sum(dim=(1, 4), keepdim=True).sqrt()  # unit root-sum-of-squares, as the case cache has
    truth = torch.randn(2, 1, 12, 10, 2, dtype=torch.float64)
    mask = (torch.rand(2, 1, 12, 10, 1) > 0.5).expand(2, 4, 12, 10, 2)  # half of k-space, 4 coils: well determined
    measured = ifftn_centered(fftn_centered(sensitivity_map_expand(truth, sens), spatial_dims=2) * mask, spatial_dims=2)
    start = torch.zeros_like(truth)
    solved = cg_data_consistency(start, measured, mask, sens, 1e-9, 120)
    assert (solved - truth).norm() / truth.norm() < 1e-4
    # a very large weight keeps the network estimate; one iteration already moves towards the data
    kept = cg_data_consistency(truth + 1, measured, mask, sens, 1e9, 5)
    torch.testing.assert_close(kept, truth + 1, rtol=1e-6, atol=1e-6)
    error = lambda n: float((cg_data_consistency(start, measured, mask, sens, 1e-3, n) - truth).norm())
    assert error(8) < error(1) < float(truth.norm())
    # gradients reach both the weight and the network estimate
    lam, estimate = torch.tensor(0.05, dtype=torch.float64, requires_grad=True), (truth + 0.3).requires_grad_()
    (cg_data_consistency(estimate, measured, mask, sens, lam, 6) - truth).square().sum().backward()
    assert torch.isfinite(lam.grad) and lam.grad != 0 and torch.isfinite(estimate.grad).all() and estimate.grad.abs().sum() > 0


def test_cg_finetune_config_only_changes_data_consistency_start_and_schedule():
    base, tuned = configuration("ours_full_final_dataset", None, None), configuration("ours_cg_finetune", None, None)
    assert tuned["phase3"].pop("data_consistency") == {"mode": "cg", "iterations": 10, "lambda_init": 0.05}
    assert tuned["paper"].pop("dc_lambda_lr") == 1e-3 and tuned["paper"].pop("pretrained").endswith("ours_full_final_dataset/train/latest.pt")
    assert tuned["num_epochs"] == 100 and not tuned["phase3"]["loss"]["flow_loss_ramp"]["enabled"]
    for cfg in (base, tuned):
        cfg["phase3"]["loss"]["flow_loss_ramp"].pop("enabled")
        for key in ("num_epochs", "exp"):
            cfg.pop(key)
        for key in ("name", "output_dir", "initialization"):
            cfg["paper"].pop(key)
    assert base == tuned


def test_sense_forward_and_adjoint_match_for_odd_native_zy_sizes():
    torch.manual_seed(2026)
    x = torch.randn(1, 4, 5, 3, 7, 9, dtype=torch.complex64)
    s = torch.randn(1, 2, 3, 7, 9, dtype=torch.complex64)
    mask = (torch.rand(1, 5, 7, 9) > 0.4).float()
    y = torch.randn(1, 4, 5, 2, 3, 7, 9, dtype=torch.complex64)
    lhs = torch.vdot(sense_forward(x, s, mask).flatten(), y.flatten())
    rhs = torch.vdot(x.flatten(), sense_adjoint(y, s, mask).flatten())
    torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=1e-4)


def test_ablation_switches_and_no_test_validation():
    for i in range(5):
        cfg = configuration(f"ablation_A{i}", Path("manifest.csv"), Path("tree.txt"))
        p = cfg["phase3"]
        assert cfg["num_cascades"] == 6 and p["num_slices"] == 3 and cfg["num_frames"] == 5
        assert p["backbone"]["spatial_dims"] == (2 if i == 0 else 3)
        assert p["flowvn_mixer"]["enabled"] == (i >= 2)
        assert p["joint_encoding"]["enabled"] == (i >= 3)
        assert p["loss"]["joint"]["enabled"] == (i >= 4)
        assert not p["enable_vaa"]
        assert cfg["data_path_val"] == [] and not cfg["paper"]["validation_enabled"]
        assert cfg["resume_ckpt"] is None


def test_manifest_preserves_test_label_and_readme_record(tmp_path):
    p = tmp_path / "manifest.csv"
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["target_file", "size_bytes", "shape", "dataset_group", "disk", "destination_path"])
        writer.writeheader()
        writer.writerow({"target_file": "/case/kdata_full.mat", "dataset_group": "ordinary_test", "disk": "Elements",
                         "destination_path": "/media/Elements/4DFlow/case/kdata_full.mat"})
        writer.writerow({"target_file": "/README.md", "dataset_group": "", "destination_path": "/media/Elements/4DFlow/README.md"})
    cases, issues = read_manifest(p)
    assert cases[0]["dataset_group"] == "ordinary_test"
    assert issues[0]["kind"] == "dataset_readme_metadata"


def test_index_cannot_relabel_a_test_case_as_train():
    original = {"directory": "/media/Elements/4DFlow/test_case", "dataset_group": "focused_test",
                "files": {"kdata_full.mat": "/media/Elements/4DFlow/test_case/kdata_full.mat"}}
    forged = {**original, "dataset_group": "train"}
    with pytest.raises(ValueError, match="original CSV"):
        validate_train_index([forged], [original])
