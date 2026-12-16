"""CPU checks for one-model fine-tuning. No MRI files or pretrained weights needed."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from f_joint import NAME, RECIPE, build, configure, train_one
from f_model import FrozenFlow
from setup_run import CONFIG
from test_velocity import synthetic
from windows import GUARD
from workflow import read_config


CPU = torch.device("cpu")


class TinyReader:
    def __init__(self, batch):
        self.batch = batch

    def train_batches(self, group, seed, epoch, skip, use_cut):
        assert use_cut
        for _ in range(skip, 2):
            yield "synthetic", self.batch


class JointTraining(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(45)
        cfg = read_config("full")
        cfg["temporal"] = json.loads((CONFIG / "experiments.json").read_text())
        cfg["training"].update(cfg["temporal"]["finetune"])
        configure(cfg, json.loads(RECIPE.read_text()))
        cfg["data"]["samples_per_case"] = 2
        cfg["training"]["epochs"] = 1
        cfg["joint_f3"].update(chunk=29, points_per_step=48)
        self.cfg = cfg
        self.b = synthetic(2, 6, 4, 8, 1, CPU)
        self.b["geometry"] = dict(nt=11, fov=[2., 16., 8.])
        self.addCleanup(setattr, GUARD, "output_root", GUARD.output_root)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = GUARD.output_root = Path(tmp.name)
        teacher, _, _ = build(cfg, NAME, CPU, initialize=False)
        # Simulate a pretrained denoiser. The author's zero-initialized tail in
        # a fresh model would block the first update to its input convolution.
        for cascade in teacher.backbone.cascades:
            torch.nn.init.normal_(cascade.denoiser.tail.weight, std=0.002)
        self.pretrained = teacher.backbone.state_dict()
        self.teacher = self.root / "teacher.pt"
        torch.save({"model": self.pretrained}, self.teacher)

    def test_reconstruction_gradients_and_zero_start(self):
        net, _, count = build(self.cfg, NAME, CPU, teacher=self.teacher)
        self.assertEqual(count, 1293712)
        self.assertTrue(all(p.requires_grad for p in net.parameters()))
        for k, v in net.backbone.state_dict().items():
            self.assertTrue(torch.equal(v, self.pretrained[k]))
        b = self.b
        y, m, c, r = b["inputs"]
        with torch.no_grad():
            baseline = net.base(y, m, c, r, b["venc"])[-1]
        y = y.masked_fill(~m.bool(), float("nan"))
        preds, (_, _, prior, delta) = net(y, m, c, r, b["venc"], b["geometry"], step=0)
        self.assertEqual(len(preds), 8)
        torch.testing.assert_close(baseline, preds[-1], rtol=0, atol=0)
        self.assertFalse(prior.requires_grad)
        self.assertTrue(delta.requires_grad)
        self.assertEqual(delta.count_nonzero().item(), 0)
        # Deliberately omit both auxiliary terms. A detached last CG or F3 must fail.
        (preds[-1] - b["target"]).abs().mean().backward()
        entries = [stage.denoiser.head.weight for stage in net.backbone.cascades]
        for p in (*entries, net.base.logit, net.base.flow_gain, net.head.mlp[-1].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_resume_and_export(self):
        reader = TinyReader(self.b)
        groups = {"train": ["synthetic"]}
        roots = [self.root / name for name in ("resumed", "whole")]
        sig = {"run": "test"}
        for root in roots:
            root.mkdir()
        train_one(self.cfg, roots[0], groups, CPU, reader, sig, teacher=self.teacher, pause_step=1)
        path = roots[0] / NAME
        self.assertFalse((path / "F3.pt").exists())
        first = torch.load(path / "last.pt", weights_only=True)
        groups_lr = first["optimizer"]["param_groups"]
        self.assertEqual([g["lr"] for g in groups_lr], [3e-5, 5e-4])
        self.assertEqual([len(g["params"]) for g in groups_lr], [136, 12])
        weights = first["model"]
        self.assertTrue(any(not torch.equal(weights["base.base." + k], v)
                            for k, v in self.pretrained.items()))
        for key in ("base.logit", "base.flow_gain", "head.mlp.4.weight"):
            self.assertGreater(weights[key].count_nonzero().item(), 0)
        train_one(self.cfg, roots[0], groups, CPU, reader, sig, resume=True)
        train_one(self.cfg, roots[1], groups, CPU, reader, sig, teacher=self.teacher)
        net, _, _ = build(self.cfg, NAME, CPU, initialize=False)
        complete = torch.load(roots[1] / NAME / "last.pt", weights_only=True)
        self.assertEqual(complete["step"], 2)
        net.load_state_dict(complete["model"])
        bundle = FrozenFlow.load(path / "F3.pt")
        for k, v in net.state_dict().items():
            self.assertTrue(torch.equal(v, bundle.state_dict()[k]), k)
        b = self.b
        with torch.no_grad():
            result, _ = net.eval()(*b["inputs"], b["venc"], b["geometry"], step=2)
            actual = bundle(*b["inputs"], b["venc"], **b["geometry"])
            torch.testing.assert_close(result[-1], actual, atol=0, rtol=0)


    def test_checkpointing_rule_keeps_gradients(self):
        """checkpoint_above only chooses where activation checkpointing is used; gradients stay the same."""
        b, grads = self.b, []
        y = b["inputs"][0]
        size = y.size(2) * y.size(4) * y.size(5)
        for limit, expected in ((0, True), (size - 1, True), (size, False)):
            self.cfg["model"]["checkpoint_above"] = limit
            net, _, _ = build(self.cfg, NAME, CPU, teacher=self.teacher)
            self.assertEqual(net.train().base.recomputing(y), expected)
            preds, _ = net(*b["inputs"], b["venc"], b["geometry"], step=0)
            (preds[-1] - b["target"]).abs().mean().backward()
            grads.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]))
            self.assertFalse(net.eval().base.recomputing(y))
        self.assertGreater(grads[0].abs().sum().item(), 0)
        torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0)
        torch.testing.assert_close(grads[0], grads[2], rtol=1e-4, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
