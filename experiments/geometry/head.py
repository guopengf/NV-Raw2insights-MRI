"""Observed k-space residual head. Neither the labels nor a target image enter this module."""
import math
import torch
from torch import nn


def flat(k):
    b,e,c,t,z,y,x=k.shape
    assert b==1 and e==4
    return k[0].permute(2,3,4,5,0,1).reshape(-1,e,c)


def dense(v,shape):
    b,e,c,t,z,y,x=shape
    assert b==1 and e==4
    return v.view(t,z,y,x,e,c).permute(4,5,0,1,2,3)[None]


class Queries:
    """Layout is (frame, kz, ky, readout, encoding, coil). No periodic padding."""
    def __init__(self,y,mask,k,venc,meta,low_radius=.35):
        assert k.shape==y.shape and tuple(mask.shape)==(1,1,1,*y.shape[3:6],1)
        self.y,self.k=flat(y),flat(k)
        self.t,self.z,self.h,self.x=y.shape[3:]
        self.nt=meta["nt"]
        self.m=mask[0,0,0,:,:,:,0].bool()
        self.device=y.device
        self.rate=self.m.float().mean()
        self.fovy,self.fovz=meta["fov"][1:]
        assert self.fovy>0 and self.fovz>0 and self.nt>=self.t
        self.off=torch.cartesian_prod(*(torch.arange(-r,r+1,device=y.device) for r in (2,1,1)))
        self.enc=torch.cat([torch.eye(4,device=y.device),
                            torch.cat([venc.new_zeros(1),venc.flatten()]).float()[:,None]/150],1)
        self.ids=(~self.m)[...,None].expand(-1,-1,-1,self.x).reshape(-1).nonzero().flatten()
        self.low=self.central(self.ids,low_radius)

    def central(self,ids,radius):
        a=ids//self.x
        z=(a//self.h)%self.z-self.z//2
        h=a%self.h-self.h//2
        return (2*z/self.z).square()+(2*h/self.h).square() <= radius**2

    def sample(self,n,seed):
        g=torch.Generator(device=self.device).manual_seed(seed)
        ids,weights=[],[]
        for part in (self.ids[self.low],self.ids[~self.low]):
            if not part.numel():
                continue
            k=min(n//2,len(part))
            idx=torch.randperm(len(part),device=self.device,generator=g)[:k]
            ids.append(part[idx])
            weights.append(torch.full((k,),len(part)/k,device=self.device))
        return torch.cat(ids),torch.cat(weights)

    def gather(self,ids,same=False):
        p=ids//self.x
        t,z,h=p//(self.h*self.z),(p//self.h)%self.z,p%self.h
        off=self.off[18:27] if same else self.off
        tt,zz,hh=[a[:,None]+d for a,d in zip((t,z,h),off.T)]
        valid=(tt>=0)&(tt<self.t)&(zz>=0)&(zz<self.z)&(hh>=0)&(hh<self.h)
        qi=(tt*self.z+zz)*self.h+hh
        valid=valid & self.m.flatten()[qi.clamp(0,self.m.numel()-1)]
        # torch.nonzero preserves lexicographic order by target index.
        row,col=valid.nonzero(as_tuple=True)
        count=valid.sum(-1)
        if not len(row):
            return count,None
        q=qi[row,col]*self.x+ids[row]%self.x
        oi=col+18 if same else col
        lag,dz,dh=self.off[oi].T
        novel=~self.m[t[row],zz[row,col],hh[row,col]]
        return self.edge_features(ids,count,row,q,oi,lag,dz,dh,novel)

    def edge_features(self,ids,count,row,q,oi,lag,dz,dh,novel):
        """Shared conditioning for the fixed support and measured nearest neighbors."""
        p=ids//self.x
        z,h=(p//self.h)%self.z,p%self.h
        same_frame=lag==0
        zc,hc=z[row]-self.z//2,h[row]-self.h//2
        inner=self.central(ids[row],.35)
        discrete=torch.stack([zc/64,hc/128,lag/2,inner.float()],-1)
        target=torch.stack([2*zc/self.z,2*hc/self.h,lag/2,inner.float()],-1)
        offset=torch.stack([20*lag/self.nt,64*dz/self.z,128*dh/self.h,
                            64*dz/self.fovz,180*dh/self.fovy],-1)
        # Only measured q enter the support. No read of unmeasured y, even for padding.
        y,kp,kq=self.y[q],self.k[ids[row]],self.k[q]
        r=y-kq
        # Zero residuals are valid. sqrt(0) would give an infinite derivative
        # in joint training, even when the initial correction is exactly zero.
        def norm(v):
            power = v.abs().square().sum(-1)
            zero = power == 0
            return power.masked_fill(zero, 1.).sqrt().masked_fill(zero, 0.)
        norms=[norm(v) for v in (y,kp,kq,r)]
        content=[torch.log1p(n) for n in norms]
        for a,b,i,j in [(kp,kq,1,2),(kp,r,1,3),(kq,r,2,3)]:
            corr=(a.conj()*b).sum(-1)/(norms[i]*norms[j]).clamp_min(1e-8)
            content.extend([corr.real,corr.imag])
        local=torch.stack([same_frame.float(),(~same_frame).float(),novel.float(),
                           count[row]/9],1)
        const=local.new_tensor([math.log(self.nt/20),self.z/64,self.h/128,
                                self.fovz/64,self.fovy/180])
        common=torch.cat([local,const.expand(len(q),-1),(20*self.rate).expand(len(q),1)],1)
        features=torch.cat([torch.stack(content,-1),self.enc.expand(len(q),-1,-1),
                            common[:,None,:].expand(-1,4,-1)],-1)
        return count,(features,oi,discrete,target,offset,r)


class Kernel(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ("same","grid","coord")
        self.kind=kind
        # Construct shared part first: identical weights for identical seed.
        self.mlp=nn.Sequential(nn.Linear(25+10,48),nn.SiLU(),nn.Linear(48,48),
                               nn.SiLU(),nn.Linear(48,2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if kind=="coord":
            self.geometry=nn.Sequential(nn.Linear(5,22),nn.SiLU(),nn.Linear(22,6))
        else:
            self.geometry=nn.Embedding(45,6)
            nn.init.normal_(self.geometry.weight,std=.15)

    def forward(self,edges,shuffle_seed=None,like=None):
        count,signals=edges
        if signals is None:
            return torch.zeros_like(like)
        features,oi,disc,target,offset,r=signals
        if self.kind=="coord":
            geo=torch.cat([target,self.geometry(offset)],1)
        else:
            geo=torch.cat([disc,self.geometry(oi)],1)
        if shuffle_seed is not None:
            gen=torch.Generator(device=geo.device).manual_seed(shuffle_seed)
            geo=geo[torch.randperm(len(geo),generator=gen,device=geo.device)]
        inputs=torch.cat([features,geo[:,None,:].expand(-1,4,-1)],-1)
        w=torch.view_as_complex(self.mlp(inputs).contiguous())
        # All encodings share the MLP. Each complex coefficient multiplies the whole coil vector.
        values=torch.view_as_real(w[...,None]*r)
        total=torch.segment_reduce(values,"sum",lengths=count,initial=0.)
        return torch.view_as_complex(total.contiguous())/count.clamp_min(1)[:,None,None]
