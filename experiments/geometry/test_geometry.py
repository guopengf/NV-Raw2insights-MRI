"""Small CPU checks. Uses only synthetic signals and the installed project code."""
import unittest
import math
import torch
from head import Queries, Kernel, flat, dense
from network import Grid, TimeKernel
from prepare import fit_stats
from experiments.geometry.evaluate import decide, gain


class GeometryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(724)
        self.y=torch.randn(1,4,3,6,4,5,2,dtype=torch.complex64)
        self.k=torch.randn_like(self.y)
        self.mask=torch.zeros(1,1,1,6,4,5,1)
        self.venc=torch.tensor([[130.,150.,165.]])
        self.meta=dict(nt=15,fov=[112.,200.,72.])

    def queries(self,mask=None):
        m=self.mask if mask is None else mask
        y=self.y.masked_fill(~m.bool(),float("nan"))
        return Queries(y,m,self.k,self.venc,self.meta)

    def test_layout_and_sampling(self):
        torch.testing.assert_close(self.y,dense(flat(self.y),self.y.shape),atol=0,rtol=0)
        a=self.queries()
        ids,w=a.sample(12,110)
        self.assertEqual(len(ids.unique()),12)
        self.assertAlmostEqual(float(w.sum()),float(len(a.ids)),places=4)
        self.assertTrue(torch.equal(ids,a.sample(12,110)[0]))

    def test_holes_boundaries_and_no_temporal_wrap(self):
        self.mask[0,0,0,-1,-1,-1,0]=1
        a=self.queries()
        sel=torch.tensor([0,1])
        e=a.gather(sel)
        self.assertIsNone(e[1])
        self.assertTrue(torch.equal(Kernel("grid")(e,like=a.k[sel]),torch.zeros_like(a.k[sel])))
        self.mask[0,0,0,1,0,1,0]=1
        a=self.queries()
        self.assertIsNone(a.gather(sel,same=True)[1])
        count,x=a.gather(sel)
        self.assertTrue(torch.equal(count,torch.ones_like(count)))
        self.assertTrue(torch.isfinite(x[0]).all())
        self.assertTrue(torch.equal(x[0][:,0,-8],torch.ones(2)))
        # If w=1, the single valid neighbor contributes exactly its own residual per x.
        net=Kernel("grid")
        with torch.no_grad():
            net.mlp[-1].bias[0]=1
        expected=(self.y-self.k)[0,:,:,1,0,1,:].permute(2,0,1)
        torch.testing.assert_close(net((count,x)),expected,atol=2e-7,rtol=2e-7)

    def test_static_support_and_zero(self):
        self.mask[0,0,0,:,0,1,0]=1
        a=self.queries()
        ids=torch.tensor([0,1,20])
        e=a.gather(ids)
        self.assertEqual(e[0].tolist(),[3,3,0])
        self.assertEqual(a.gather(ids,True)[0].tolist(),[1,1,0])
        self.assertEqual(int(torch.count_nonzero(e[1][0][:,:,-8])),0)
        for kind in ("same","grid","coord"):
            net=Kernel(kind)
            self.assertEqual(sum(x.numel() for x in net.parameters()),4448)
            edges=a.gather(ids,same=kind=="same")
            d=net(edges)
            self.assertTrue(torch.equal(d,torch.zeros_like(d)))
            (d-self.k.flatten()[0]).abs().mean().backward()
            self.assertTrue(torch.isfinite(net.mlp[-1].weight.grad).all())
            with torch.no_grad():
                net.mlp[-1].bias[0]=1.
            corrected=net(edges)
            self.assertEqual(int(torch.count_nonzero(corrected[-1])),0)
            vals=(self.y-self.k)[0,:,:,0:3,0,1,0].mean(-1)
            if kind!="same":
                torch.testing.assert_close(corrected[0],vals)

    def test_discrete_and_continuous_conditions(self):
        self.mask[0,0,0,:,1,0,0]=1
        a=self.queries()
        _,(feats,oi,d,t,o,r)=a.gather(torch.tensor([0]))
        self.assertEqual(oi.tolist(),[25,34,43])
        self.assertEqual(d[:,2].tolist(),[0,.5,1])
        torch.testing.assert_close(o[:,0],torch.tensor([0.,20/15,40/15]))
        self.assertTrue(torch.isfinite(feats).all() and torch.isfinite(r).all())

    def test_standardization_train_only(self):
        recs=[dict(id=n,role="train" if n<2 else "dev",windows=[dict(ts=list(range(6)))]) for n in range(3)]
        shapes=[[4,n] for n in (11,20,25)]
        for mode in ("index_T_std","inr_T_std"):
            a=fit_stats(recs,shapes,mode)
            self.assertEqual(a["edges"],36)
            self.assertEqual(a,fit_stats(recs[:2],shapes,mode))
            self.assertAlmostEqual(a["mean"][1],math.log(11/20)/2)
            with self.assertRaises(ValueError):
                TimeKernel(mode,16,32,2)
            net=TimeKernel(mode,16,32,2,a)
            with self.assertRaises(ValueError):
                net(Grid.make(11,"cpu",{"complete_cycle":True}),torch.arange(6),torch.arange(6),2)
            inputs=[]
            net.mlp.register_forward_pre_hook(lambda layer,args:inputs.append(args[0]))
            for n in (11,20):
                z=net(Grid.make(n,"cpu"),torch.arange(6),torch.arange(6),2)
                self.assertLess(float(z.detach().sum(-1).abs().max()),1e-6)
            valid=(torch.arange(6)[:,None]-torch.arange(6)).abs()
            coords=torch.cat([x[(valid>0)&(valid<=2)] for x in inputs])
            torch.testing.assert_close(coords.mean(0),torch.zeros(2),atol=1e-6,rtol=0)
            torch.testing.assert_close(coords.std(0,unbiased=False),torch.ones(2),atol=1e-6,rtol=0)

    def test_gate(self):
        self.assertIsNone(gain(torch.tensor(0.),torch.tensor(0.)))
        plan=dict(heads=["same","grid","coord"],decision=dict(min_G=1e-4,positive_scans=3,simple_tie=1e-4))
        def row(k,g,n=5,adj=1.,method="gaussian"):
            return dict(method=method,head=k,G=g,positive=n,Gadj=adj)
        reject=[row("same",1e-4),row("grid",.1,2),row("coord",.2,adj=-.3),
                row("shuffle",.6),row("same",.5,method="uih")]
        self.assertIsNone(decide(reject,plan))
        self.assertEqual(decide([row("coord",.00105),row("grid",.001)],plan),"grid")
        self.assertEqual(decide([row("coord",.0012),row("grid",.001)],plan),"coord")


if __name__=="__main__":
    unittest.main()
