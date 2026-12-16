"""Full-loader contract using generated scans only."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from observations import Reader
from setup_run import CONFIG
from test_full import fixture
from transfer import options
from workflow import read_config

from scripts.temporal_full import full_budget
from scripts.compare_temporal import improvements


def config():
    cfg = read_config("full")
    cfg["data"].update(open_time=True, dev_rates=[30, 40, 50], dev_method="gaussian")
    cfg["temporal"] = json.loads((CONFIG / "experiments.json").read_text())
    return cfg


class OnlineTraining(unittest.TestCase):
    def test_paired_effect_direction_and_rates(self):
        def values(first, second):
            return [
                dict(
                    id="case", window="block", R=r, relerr=m, ang_deg=2 * m, nrmse=m / 2
                )
                for r, m in [(30, first), (50, second)]
            ]

        rows = {"continue": values(1.0, 3.0), "joint": values(0.5, 2.5)}
        recipe = [["joint vs FlowMoDL", "continue", "joint"]]
        mean, r30, r50 = improvements(rows, recipe)
        self.assertEqual(mean["relerr_reduction_pct"], 25)
        self.assertEqual(r30["ang_deg_better"], 1)
        self.assertEqual(r50["nrmse_reduction"], 0.25)
        rows["joint"].pop()
        with self.assertRaises(ValueError):
            list(improvements(rows, recipe))

    def test_suite_and_profile(self):
        c = config()
        pairs = [
            ("train", dict(dataset_group="train", case_id=f"stub{i}"))
            for i in range(694)
        ]
        self.assertEqual(full_budget(c, pairs), 5552)
        with self.assertRaises(ValueError):
            full_budget(c, pairs[:-1])
        with self.assertRaises(ValueError):
            full_budget(c, pairs + [pairs[0]])
        with self.assertRaises(ValueError):
            full_budget(dict(c, profile="quick"), pairs)
        policy = c["online_undersampling"]
        for changes in [
            dict(enabled=False),
            dict(rate_mode="integer"),
            dict(methods=["gaussian"]),
            dict(rate_range=[10, 40]),
        ]:
            with self.assertRaises(ValueError):
                full_budget(dict(c, online_undersampling={**policy, **changes}), pairs)
        suite = json.loads((CONFIG / "full_suite.json").read_text())
        variants = suite["ablations"]
        self.assertEqual(len(variants), len(set(variants)))
        self.assertIn("continue", variants)
        self.assertIn(suite["model"], variants)
        for method in variants:
            options(c, method)
        for _, a, b in suite["comparisons"]:
            self.assertIn(a, variants + ["frozen"])
            self.assertIn(b, variants)

    def test_reader_actual_online_masks_across_epochs_and_models(self):
        c = config()
        c["data"].update(x_slices=2, samples_per_case=2)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scan = fixture(root, (4, 9, 1, 36, 112, 5))
            group = [scan]
            for family in ("gaussian", "pr4d", "pseudo", "uih"):
                c["online_undersampling"]["methods"] = [family]

                def reader(name):
                    return Reader(
                        c,
                        root,
                        [("train", scan)],
                        options(c, name),
                        torch.device("cpu"),
                        {},
                    )

                baseline = reader("continue")
                augmented = reader("joint")

                def batches(r, epoch, skip=0):
                    return [
                        b for _, b in r.train_batches(group, 2026, epoch, skip, False)
                    ]

                x, y = batches(baseline, 1), batches(augmented, 1)
                self.assertEqual(len(x), 2)
                self.assertEqual(y[0]["R"], y[1]["R"])
                self.assertNotEqual(y[0]["R"], batches(augmented, 2)[0]["R"])
                resumed = batches(augmented, 1, 1)
                self.assertEqual(len(resumed), 1)
                torch.testing.assert_close(resumed[0]["inputs"][0], y[1]["inputs"][0])
                for a, b in zip(x, y):
                    r = b["R"]
                    self.assertEqual(family, b["method"])
                    self.assertTrue(10 <= r <= 50 and not float(r).is_integer())
                    self.assertTrue(
                        torch.all(b["mask"].sum(dim=(4, 5)) == int(36 * 112 / r))
                    )
                    for i in range(4):
                        torch.testing.assert_close(a["inputs"][i], b["inputs"][i])
                    ctx = b["inputs"][-1]
                    self.assertEqual(ctx.low.shape[2], 9)
                    self.assertEqual(ctx.local.shape[0], 6)
                    self.assertTrue(torch.all(ctx.local.diff() == 1))
                    self.assertTrue(torch.isfinite(ctx.low).all())
            self.assertFalse((root / "paired").exists())
            self.assertFalse(list(root.rglob("*.pt")))


if __name__ == "__main__":
    unittest.main()
