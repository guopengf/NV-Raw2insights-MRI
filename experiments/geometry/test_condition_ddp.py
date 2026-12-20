"""CPU regression checks for the triggered CG floor, frozen training and DDP coverage."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import torch

from condition_flow import ADAPTIVE_FORMAT, FLOOR_FORMAT, ConditionFlow, FORMAT, stage_floors
from ddp_data import load_cpu, plans, prefetch, to_batch
from floor_policy import schedule
from full_data import case_windows
from test_full import ToyMasks, fixture
from test_velocity import synthetic
from train_condition_ddp import TrainingLoss, configuration, initialize, should_finish, verify_frozen
from train_scratch import add_floor_options
from velocity_cg import solve_dc

CPU = torch.device("cpu")


class FrozenChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(49)
        self.cfg = configuration(10, 48)
        spec = self.cfg["model"]
        spec.update(amp_bf16=False, cg_steps=3, transport=dict(width=8, steps=3, sigma=0.05))
        spec["design"].update(points_per_step=50, chunk=110)
        self.batch = b = synthetic(2, 4, 9, 11, 2, CPU)
        b["geometry"] = dict(nt=4, fov=[4.0, 22.0, 18.0])
        b["descriptor"] = dict(
            mask=b["inputs"][1][0, 0, 0, :, :, :, 0].clone(),
            ts=list(range(4)),
            family="gaussian",
            anatomy="Aorta",
            spacing_xyz_mm=[2.0] * 3,
        )

    def predict(self, net):
        b = self.batch
        return net(*b["inputs"], b["venc"], **b["geometry"], descriptor=b["descriptor"], details=True)

    def test_format(self):
        spec = self.cfg["model"]
        self.assertEqual(stage_floors(0.05), (0.05,) * 8)
        for x in (-1, float("nan"), float("inf"), [0.05] * 7, [1, -1] * 4):
            with self.assertRaises(ValueError):
                stage_floors(x)
        with self.assertRaises(ValueError):
            ConditionFlow(dict(spec, format=FORMAT))
        with self.assertRaises(ValueError):
            ConditionFlow(dict(spec, stage="S3"))
        with self.assertRaises(ValueError):
            ConditionFlow(dict(spec, stage="S5"), legacy=True)

    @torch.no_grad()
    def test_both_triggers_and_unchanged_reliable_path(self):
        spec = self.cfg["model"]
        spec.update(format=FLOOR_FORMAT, lambda_floor=[0.05 * (i + 1) for i in range(8)])
        net = ConditionFlow(spec).eval()
        for k, stage in enumerate(net.base.base.cascades):
            for p in stage.lam_mlp.parameters():
                p.zero_()
            stage.lam_raw.fill_(-9 if k % 2 == 0 else 1.0)
        old = dict(spec, format=FORMAT)
        old.pop("lambda_floor")
        baseline = ConditionFlow(old).eval()
        baseline.load_state_dict(net.state_dict())
        limits = net.limits
        for name in (None, "rho", "rho_diff"):
            quality = dict(limits)
            if name:
                quality[name] *= 1.01
            with patch("condition_flow.reliability", return_value=quality):
                with patch("velocity_cg.solve_dc", wraps=solve_dc) as calls:
                    result, info = self.predict(net)
                ref, _ = self.predict(baseline)
            self.assertEqual(info["trigger"], name is not None)
            self.assertEqual(torch.equal(ref, result), name is None)
            self.assertEqual(calls.call_count, 8)
            for k, call in enumerate(calls.call_args_list):
                stage = net.base.base.cascades[k]
                expected = stage._effective_lam(self.batch["inputs"][3], call.args[1])
                if name:
                    expected = expected.clamp_min(net.lambda_floor[k])
                self.assertTrue(torch.equal(expected, call.args[5]))

    @torch.no_grad()
    def test_adaptive_cg_and_snapshot(self):
        spec = self.cfg["model"]
        self.assertEqual(spec["format"], ADAPTIVE_FORMAT)
        fixed = ConditionFlow(dict(spec, format=FLOOR_FORMAT)).eval()
        adaptive = ConditionFlow(spec).eval()
        adaptive.load_state_dict(fixed.state_dict())
        self.assertIsNone(adaptive.anchors)
        with self.assertRaises(ValueError):
            ConditionFlow(dict(spec, format=ADAPTIVE_FORMAT, lambda_floor=0.0))

        limits = adaptive.limits
        with patch("condition_flow.reliability", return_value=dict(limits)):
            y, info = self.predict(adaptive)
            self.assertFalse(info["trigger"])
            self.assertEqual(info["floor_first"], 0.0)
            self.assertEqual(info["floor_last"], 0.0)
            self.assertTrue(torch.equal(y, self.predict(fixed)[0]))

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "adaptive.pt"
            torch.save(dict(experiment="S6", model_config=adaptive.spec, model=adaptive.state_dict()), path)
            restored = ConditionFlow.load(path)
        for key in ("rho", "rho_diff"):
            quality = dict(limits)
            quality[key] *= 2
            with patch("condition_flow.reliability", return_value=quality):
                with patch("velocity_cg.solve_dc", wraps=solve_dc) as calls:
                    y, info = self.predict(adaptive)
                self.assertTrue(torch.equal(y, self.predict(restored)[0]))
            self.assertEqual(info["q"], 2.0)
            self.assertAlmostEqual(info["floor_first"], 0.025)
            self.assertAlmostEqual(info["floor_last"], 0.1)
            self.assertEqual(calls.call_count, 8)
            for k, call in enumerate(calls.call_args_list):
                stage = adaptive.base.base.cascades[k]
                lam = stage._effective_lam(self.batch["inputs"][3], call.args[1])
                floor = 0.025 * 4 ** (k / 7)
                self.assertTrue(torch.equal(call.args[5], lam.clamp_min(floor)))

    def test_frozen_graph_and_reload(self):
        spec = self.cfg["model"]
        source = dict(spec, format=FORMAT, stage="S3")
        source.pop("lambda_floor")
        model = ConditionFlow(source)
        # An untrained zero readout would block every upstream FiLM gradient when frozen.
        for stage in model.base.base.cascades[-2:]:
            torch.nn.init.normal_(stage.denoiser.tail.weight, std=0.01)
        ck = dict(model_config=source, model=model.state_dict(), epoch=40, experiment="B8F_F3")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "toy.pt"
            torch.save(ck, path)
            net, fixed = initialize(self.cfg, path)
            self.assertIsNone(net.anchors)
            self.assertFalse(net.base.training or net.head.training)
            self.assertEqual(len(fixed), 148)
            loss, stats = TrainingLoss(net, self.cfg["training"])(self.batch, 1, 3, 0)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(stats["matching"]))
            for name, p in net.named_parameters():
                if name.startswith(("film.", "transport.")):
                    self.assertTrue(torch.isfinite(p.grad).all())
                else:
                    self.assertIsNone(p.grad)
            for block in (net.film, net.transport):
                self.assertGreater(sum(p.grad.norm() for p in block.parameters()), 0.0)
            verify_frozen(net, fixed)
            torch.save(dict(experiment="S6", model_config=net.spec, model=net.state_dict()), path)
            restored = ConditionFlow.load(path)
            self.assertTrue(torch.equal(self.predict(restored)[0], self.predict(net.eval())[0]))
            torch.save(dict(ck, epoch=39), path)
            with self.assertRaises(ValueError):
                initialize(self.cfg, path)
            ck["model"].pop(next(iter(fixed)))
            torch.save(ck, path)
            with self.assertRaises(ValueError):
                initialize(self.cfg, path)


class ScheduleChecks(unittest.TestCase):
    def test_default_and_explicit_floor_modes(self):
        for scratch in (False, True):
            p = argparse.ArgumentParser()
            add_floor_options(p, scratch=scratch)
            self.assertEqual(p.parse_args([]).floor_format, ADAPTIVE_FORMAT)
            self.assertEqual(p.parse_args(["--adaptive"]).floor_format, ADAPTIVE_FORMAT)
            self.assertEqual(p.parse_args(["--fixed-floor"]).floor_format, FLOOR_FORMAT)
            if scratch:
                self.assertEqual(p.parse_args(["--no-floor"]).floor_format, FORMAT)
        self.assertEqual(configuration(1, None, adaptive=False)["model"]["format"], FLOOR_FORMAT)

    def test_adaptive_schedule_and_batch(self):
        for world in (2, 4):
            cfg = configuration(1, None, world=world)
            self.assertEqual(cfg["model"]["format"], ADAPTIVE_FORMAT)
            self.assertEqual(cfg["training"]["accumulation"] * world, 4)
        limits = dict(rho=1.0, rho_diff=2.0)
        self.assertEqual(schedule(limits, limits), (1.0, (0.0,) * 8))
        for q in (1.01, 2.0, 20.0):
            measured, floors = schedule(dict(rho=0.0, rho_diff=2 * q), limits)
            self.assertEqual(measured, q)
            self.assertTrue(all(a < b for a, b in zip(floors, floors[1:])))
            for a, b in zip(floors, reversed(floors)):
                self.assertAlmostEqual(a * b, 0.05 ** 2)
        for bad in (float("nan"), float("inf"), -1.0):
            with self.assertRaises(ValueError):
                schedule(dict(rho=bad, rho_diff=0.0), limits)

    def test_full_coverage_and_budget(self):
        row = dict(shape=json.dumps([4, 10, 2, 8, 10, 12]), target_file="/toy/kdata_full.mat")
        train = [dict(dataset_group="train", rows=[row]) for _ in range(694)]
        first = plans(train, 1, 2026)
        self.assertEqual(first, plans(train, 1, 2026))
        self.assertNotEqual(first, plans(train, 2, 2026))
        for rank in first:
            self.assertEqual(sum(c for _, _, c, _ in rank), 1388)
        pairs = [(i, a + j) for rank in first for i, a, c, _ in rank for j in range(c)]
        self.assertEqual(sorted(pairs), [(i, j) for i in range(694) for j in range(8)])
        train[-1]["dataset_group"] = "held_out"
        with self.assertRaises(ValueError):
            plans(train, 1, 2026)
        self.assertFalse(should_finish(1, 10, 4 * 3600, 48))
        self.assertTrue(should_finish(1, 10, 5 * 3600, 48))
        self.assertTrue(should_finish(1, 1, 1, None))

    def test_packed_and_split_readout_resume(self):
        cfg = configuration(1, None)
        cfg["data"].update(frames=4, x_slices=2)
        with tempfile.TemporaryDirectory() as d:
            case = fixture(Path(d), shape=(4, 7, 2, 9, 11, 4))
            with h5py.File(case["files"]["kdata_full.mat"], "r+") as f:
                key = "kdata_full"
                raw = f[key][...]
                del f[key]
                f.create_dataset(key, data=raw, chunks=raw.shape, compression="gzip")
            for row in case["rows"]:
                if row["target_file"].endswith("/kdata_full.mat"):
                    row["size_bytes"] = Path(case["files"]["kdata_full.mat"]).stat().st_size
            train = [case] * 6
            meta = [(dict(nt=7, fov=[8.0, 22.0, 18.0]), [2.0] * 3, "Aorta")] * 6
            expected = list(case_windows(cfg, case, 1, 0, ToyMasks()))
            with (
                patch("ddp_data.sampler", return_value=ToyMasks()),
                patch("ddp_data.available_bytes", return_value=2**40),
            ):
                for rank in range(4):
                    stream = prefetch(load_cpu(cfg, train, 1, rank, 7, meta), 2)
                    ids = []
                    for item in stream:
                        idx = item[1]
                        ids.append(idx)
                        self.assertTrue(torch.equal(item[3]["full"], expected[idx]["full"]))
                        _, _, _, b = to_batch(item, CPU)
                        self.assertEqual(b["descriptor"]["ts"], expected[idx]["ts"].tolist())
                    lo = 4 * (rank // 2)
                    self.assertEqual(ids, [7] + list(range(lo, lo + 4)))


if __name__ == "__main__":
    unittest.main()
