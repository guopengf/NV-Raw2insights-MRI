"""Reuse the evaluation checkout in its own Python package, without shadowing the training code."""

import importlib
import sys
from types import ModuleType
from pathlib import Path
import numpy as np
from windows import GUARD, sha256


class Official:
    def __init__(self, repo, eval_dir=None):
        if not repo:
            raise ValueError(
                "Set FLOW_PAPER_ROOT to the haosen/baselin_ablation checkout"
            )
        self.root = Path(repo).resolve()
        package = self.root / "experiments/paper"
        name = "_flow_paper_" + sha256(package / "common/case_data.py")[:12]
        if name not in sys.modules:
            module = ModuleType(name)
            module.__path__ = [str(package)]
            sys.modules[name] = module
        sys.dont_write_bytecode = True
        if str(self.root) not in sys.path:
            sys.path.append(str(self.root))
        self.evaluation = importlib.import_module(name + ".evaluate")
        self.data = importlib.import_module(name + ".common.case_data")
        self.schedule = importlib.import_module(name + ".common.windows")
        self.settings = self.data.read_pipeline(
            self.root / "configs/paper/evaluation.json"
        )
        if eval_dir:
            self.settings["metrics"]["eval_code_dir"] = str(eval_dir)
        self.core = None

    def load(self, case, root):
        return self.data.FullCase(case, root / "official_cache", GUARD)

    def score(self, data, recon):
        if self.core is None:
            self.core = self.evaluation.official_core(
                self.settings["metrics"]["eval_code_dir"]
            )
        metrics = self.evaluation.score(
            data, recon, self.settings["metrics"], *self.core
        )
        if not all(np.isfinite(v) for v in metrics.values()):
            raise ValueError("Nonfinite official metrics")
        return metrics
