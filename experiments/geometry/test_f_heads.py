"""CPU regression tests for matched heads, exact nearest support and full-data stages."""
from functools import partial
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from f_full import train, load_base
from f_heads import MeasuredQueries, nearest_table, residual_loss, settings, build_heads
from f_model import FrozenFlow
from observations import Reader
from setup_run import CONFIG
from trainer import run
from transfer import construct, options
from test_full import fixture
from windows import GUARD, sha256
from workflow import read_config, freeze

CPU = torch.device("cpu")


class FrozenHeads(unittest.TestCase):
    def test_nearest_matches_exact_top_k(self):
        torch.manual_seed(845)
        mask = torch.rand(6,7,11)<.085
        nt = 17
        cfg = settings()["nearest"]
        table = nearest_table(mask,nt,cfg)
        idx = torch.arange(mask.numel())
        sites = torch.stack((idx//77,idx//11%7,idx%11),dim=-1)
        scale = torch.tensor([20/nt,64/7,128/11])
        obs = idx[mask.flatten()]
        self.assertTrue((table[obs]==-1).all())
        for q in idx[~mask.flatten()][::4]:
            valid = obs[(sites[obs,0]-sites[q,0]).abs()<=2]
            expected = ((sites[valid]-sites[q])*scale).square().sum(-1).sort().values[:4]
            actual = table[q,table[q]>=0]
            self.assertEqual(len(actual.unique()),len(actual))
            self.assertTrue(mask.flatten()[actual].all())
            torch.testing.assert_close(((sites[actual]-sites[q])*scale).square().sum(-1),expected)

    def test_no_wrap_or_missing_access(self):
        cfg = settings()
        mask = torch.zeros(1,1,1,6,3,5,1)
        mask[0,0,0,5,1,3,0] = 1
        signal = torch.randn(1,4,2,6,3,5,2,dtype=torch.complex64)
        y = signal.masked_fill(~mask.bool(),float("nan"))
        q = MeasuredQueries(y,mask,torch.zeros_like(y),torch.ones(1,3),
                            dict(fov=[15.,30.,6.],nt=17),cfg)
        ids = torch.tensor([0,1,90,91])
        edges = q.nearest(ids)
        self.assertEqual(edges[0].tolist(),[0,0,1,1])
        self.assertTrue(torch.isfinite(edges[1][0]).all())
        net = build_heads(cfg,["F3"],CPU)["F3"]
        self.assertTrue((net(edges)==0).all())
        with torch.no_grad():
            net.mlp[-1].bias[0] = 1.
        torch.testing.assert_close(net(edges)[2:],signal[0,:,:,5,1,3,:].permute(2,0,1))
        self.assertTrue((net(edges)[:2]==0).all())

    def test_normalized_difference_term(self):
        y = torch.randn(20,4,3,dtype=torch.complex64)
        weights = torch.linspace(1,4,20)
        cfg = settings()
        for pred,value in [(torch.zeros_like(y),1),(y,0)]:
            total,main,delta = residual_loss(y,pred,weights,cfg)
            torch.testing.assert_close(total,total.new_tensor(float(value)))
        common = torch.ones_like(y)
        total,main,delta = residual_loss(y,y-common,weights,cfg)
        self.assertGreater(main,0.)
        self.assertLess(delta,1e-12)
        self.assertTrue(torch.isfinite(residual_loss(common,common,weights,cfg)[0]))

    def test_full_frozen_transfer_resume_and_export(self):
        torch.set_num_threads(1)
        torch.manual_seed(46)
        old = GUARD.output_root
        self.addCleanup(setattr,GUARD,"output_root",old)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            GUARD.output_root = root
            data = root/"data"
            data.mkdir()
            shape = (4,8,1,36,112,2)
            case = fixture(data,shape)
            (data/"params.csv").write_text(
                "VENC,venc_order,spatial_order,matrix_size,FOV,resolution\n"
                "90;110;145,AP;RL;HF,z;y;x,4;8;1;36;112;2,4;224;72,2;2;2\n")
            for row in case["rows"]:
                row["size_bytes"] = (data/Path(row["target_file"]).name).stat().st_size
            cfg = read_config("full")
            cfg["temporal"] = json.loads((CONFIG/"experiments.json").read_text())
            cfg["training"].update(cfg["temporal"]["finetune"])
            cfg["training"].update(freeze_backbone=True,epochs=1)
            cfg["data"].update(frames=6,x_slices=1,samples_per_case=2,open_time=True,
                               dev_method="gaussian",dev_rates=[30,40,50])
            cfg["experiments"]["velocity"] = [False,False,True]
            cfg["online_undersampling"]["methods"] = ["gaussian"]
            teacher = root/"teacher.pt"
            torch.save({"model":construct(cfg,"velocity",CPU,False)[0].base.state_dict()},teacher)
            stage1 = root/"stage1"
            sig = freeze(stage1,dict(config=cfg,teacher_sha256=sha256(teacher),manifest="synthetic"))
            pairs = [("train",case)]
            reader = Reader(cfg,stage1,pairs,options(cfg,"velocity"),CPU,{})
            run(stage1,cfg,dict(train=[case]),"velocity",CPU,reader,sig,
                factory=partial(construct,teacher=teacher))
            source = stage1/"velocity/last.pt"
            base,spec = load_base(cfg,CPU,teacher,source,"synthetic")
            with self.assertRaises(ValueError):
                load_base(cfg,CPU,teacher,source,"wrong cohort")
            design = settings()
            design["points_per_step"] = 96
            args = SimpleNamespace(only=["F1","F2","F3"],epochs=1,resume=False,save_every=10,pause_step=1)
            part, whole = root/"part",root/"whole"
            for path in (part,whole):
                path.mkdir()
            def step(path):
                train(args,cfg,path,pairs,design,2,CPU,base,spec,sig,[case])
            step(part)
            args.resume,args.pause_step = True,None
            step(part)
            args.resume = False
            step(whole)
            _,b = next(reader.train_batches([case],2026,1,0,True))
            y,m,c,r = b["inputs"]
            for name in args.only:
                a = FrozenFlow.load(part/(name+".pt"))
                d = FrozenFlow.load(whole/(name+".pt"))
                self.assertTrue(all(torch.equal(v,d.state_dict()[k]) for k,v in a.state_dict().items()))
                self.assertFalse(any(p.requires_grad for p in a.parameters()))
                if name=="F3":
                    v = b["venc"]
                    result = a(y,m,c,r,v,nt=8,fov=(4,224,72))
                    padded = y.masked_fill(~m.bool(),float("nan"))
                    torch.testing.assert_close(result,a(padded,m,c,r,v,nt=8,fov=(4,224,72)))
                    self.assertTrue(torch.isfinite(result).all())


if __name__=="__main__":
    unittest.main()
