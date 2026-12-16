"""Self-contained frozen model exports. Inputs are normalized hybrid-space measurements."""
import torch
from torch import nn
from model import make_sense_ops
from velocity_cg import VelocityUnroll

if __package__:
    from .f_heads import MeasuredQueries, build_heads, predict_delta, dense
else:
    from f_heads import MeasuredQueries, build_heads, predict_delta, dense


class FrozenFlow(nn.Module):
    """Add one learned complex correction before the original final B8F solve."""

    def __init__(self, base, head, name, design):
        super().__init__()
        if base.mode != "B8F" or base.steps != 30 or len(base.base.cascades) != 8:
            raise ValueError("Expected the eight-stage B8F model with 30 CG steps")
        self.base = base
        self.head = head
        self.name = name
        self.design = design
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, y, mask, coils, rate, venc, *, nt, fov):
        """One consecutive time tile. nt is the original frame count, FOV in x,y,z order."""
        if self.training:
            raise RuntimeError("FrozenFlow is inference only")
        if not (y.ndim == 7 and y.shape[:2] == (1,4) and len(fov) == 3
                and nt >= y.shape[3] and all(x > 0 for x in fov)):
            raise ValueError("Expected one four-encoding window and valid scan metadata")
        safe_y = torch.where(mask.bool(), y, 0.)
        meta = dict(nt=int(nt), fov=list(map(float, fov)))
        f, adj = make_sense_ops(coils, decouple_readout=True)

        def correct(k, den, x, r):
            z = den(x, usrate=r)
            if k != 7:
                return z
            queries = MeasuredQueries(safe_y,mask,f(z),venc,meta,self.design)
            delta = predict_delta(queries,self.head,self.name,self.design)
            return z + adj(dense(delta,y.shape))

        return self.base._unroll(safe_y,mask,coils,rate,venc,correct)[-1]

    def export(self, model_config, step):
        return dict(format="frozen-flow-v1", name=self.name, step=step,
                    design=self.design, model_config=model_config, model=self.state_dict())

    @classmethod
    def load(cls, path, device="cpu"):
        device = torch.device(device)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["format"] != "frozen-flow-v1":
            raise ValueError("Use an exported F1/F2/F3 checkpoint")
        name,design = state["name"],state["design"]
        spec = dict(state["model_config"])
        if device.type != "cuda" or not torch.cuda.is_bf16_supported():
            spec["amp_bf16"] = False
        base = VelocityUnroll("B8F",spec)
        model = cls(base,build_heads(design,[name],device)[name],name,design)
        model.load_state_dict(state["model"],strict=True)
        return model.to(device)
