"""Synthetic algebra, attention, training and paired-report tests. No scans or GPU."""

import inspect
import unittest

import torch
from model import JointUnroll, coordinates, make_sense_ops
from trainer import forward
from velocity_cg import (
    VelocityUnroll,
    center_attention,
    correction,
    flow_attention,
    relative_venc,
    solve_dc,
    velocity_metric,
    velocity_rows,
)
from windows import make_batch
from workflow import read_config


def synthetic(c, t, z, y, x, device):
    def random_complex(*shape):
        return torch.randn(*shape, dtype=torch.complex64, device=device)

    coils = random_complex(1, c, z, y, x)
    coils = coils / torch.linalg.vector_norm(coils, dim=1, keepdim=True)
    f, _ = make_sense_ops(coils, True)
    win = dict(
        full=f(random_complex(1, 4, t, z, y, x)),
        coils=coils,
        roi=torch.ones(1, z, y, x, device=device),
        venc=torch.tensor([[90.0, 110.0, 135.0]], device=device),
        masks=[
            {
                "mask": (torch.rand(t, z, y) < 0.17).byte(),
                "R": 30.0,
                "method": "synthetic",
            }
        ],
    )
    win["masks"][0]["mask"][:, z // 2, y // 2] = 1
    return make_batch(win, 0, True)


MODES = ("B8", "B8F", "B7", "B2g")
CFG = read_config("scale")
CPU = torch.device("cpu")
CONFIG = dict(CFG["model"], cg_steps=3, amp_bf16=False)


def metric(z, v):
    frame = coordinates(z)
    rr = velocity_rows(frame, relative_venc(v, z))
    return lambda h: velocity_metric(frame[0], rr, h)


def dot(u, v):
    return (u.conj() * v).real.sum()


class VelocityChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    def test_reference_and_common_rotation(self):
        z = torch.ones(1, 4, 1, 1, 1, 1, dtype=torch.complex128)
        K = metric(z, torch.ones(1, 3))
        t = 1j * torch.eye(4, dtype=torch.float64)
        mat = torch.stack([K(h.reshape_as(z)).imag.flatten() for h in t])
        torch.testing.assert_close(
            torch.linalg.eigvalsh(mat),
            torch.tensor([0.0, 0.5, 0.5, 2.0], dtype=mat.dtype),
        )
        torch.testing.assert_close(mat[0, 0], 3 * mat[1, 1])
        torch.testing.assert_close(K(z), z * 0)
        torch.testing.assert_close(K(1j * z), z * 0)

    def test_velocity_derivative_and_psd(self):
        z = torch.randn(2, 4, 2, 3, 4, 2, dtype=torch.complex128)
        venc = torch.tensor(
            [[40.0, 120.0, 150.0], [140.0, 130.0, 75.0]], dtype=torch.float64
        )
        u, w = torch.randn_like(z), torch.randn_like(z)
        K = metric(z, venc)
        torch.testing.assert_close(dot(u, K(w)), dot(K(u), w))
        torch.testing.assert_close(K(z), z * 0)
        torch.testing.assert_close(K(1j * z), z * 0)
        for h in (u, w):
            self.assertGreaterEqual(dot(h, K(h)), 0.0)
            self.assertLessEqual(dot(h, K(h)), 3 * dot(h, h))

        # Compare the quadratic form with a numerical derivative of the velocity decoder.
        def velocity(x):
            return (x[:, 1:] * x[:, :1].conj()).angle() * weights

        weights = venc.view(2, 3, 1, 1, 1, 1) / torch.pi
        dd = (velocity(z + 1e-7 * u) - velocity(z - 1e-7 * u)) / (2e-7)
        inv2 = 1 / z.abs().square()
        trace = (weights.square() * (inv2[:, :1] + inv2[:, 1:])).sum(1, keepdim=True)
        torch.testing.assert_close(
            (u.conj() * K(u)).real.sum(1, keepdim=True),
            3 * dd.square().sum(1, keepdim=True) / trace,
            rtol=3e-6,
            atol=1e-8,
        )
        for rho in [0.25, 4.0]:
            delta = correction(
                coordinates(z),
                relative_venc(venc, z),
                torch.tensor(rho),
                torch.tensor(2.0),
            )
            q = dot(u, u + delta * K(u)) / dot(u, u)
            self.assertTrue(0.25 <= q <= 4.0)
        torch.testing.assert_close(K(u), metric(z, 10 * venc)(u))
        for value in [0.0, -1.0, float("nan")]:
            with self.assertRaises(ValueError):
                relative_venc(torch.tensor([[value, 2.0, 3.0], [4.0, 5.0, 6.0]]), z)

    def test_cg_solution_including_rhs(self):
        z = torch.randn(1, 4, 1, 1, 1, 1, dtype=torch.complex128)
        y = torch.randn_like(z)
        fr = coordinates(z)
        v = relative_venc(torch.tensor([[80.0, 120.0, 150.0]]), z)
        lam = 0.17
        rho = z.real.new_tensor(0.84)
        diag = torch.tensor([0.25, 0.34, 0.29, 0.52], dtype=torch.float64).reshape_as(
            z.real
        )

        def normal(x):
            return diag * x

        for mode in ["B7", "B8", "B8F"]:
            gain = torch.tensor(0.2) if mode == "B8F" else None
            x = solve_dc(mode, z, y, normal, normal(z), lam, fr, v, rho, gain, 30)
            h = x - z
            d = correction(fr, v, rho, gain)
            adj = (
                3 * h / 8
                if mode == "B7"
                else velocity_metric(fr[0], velocity_rows(fr, v), h)
            )
            torch.testing.assert_close(
                normal(x) + lam * (h + d * adj), y, atol=1.1e-5, rtol=0
            )

    def test_attention_no_labels_wrap_and_low_signal(self):
        z = torch.ones(2, 4, 5, 7, 7, 5, dtype=torch.complex128)
        v = relative_venc(torch.ones(2, 3), z)

        def score(x):
            return flow_attention(coordinates(x), v)

        self.assertEqual(score(z).max(), 0.0)
        self.assertEqual(score(z * 0).max(), 0.0)
        # Steady flow in sample 1, wrapped pulsatile phase in sample 2.
        z[0, 1, :, 2:5, 2:5, 1:4] *= torch.exp(torch.tensor(0.38j))
        z[1, 2, 1:4, 2:5, 2:5, 1:4] *= torch.exp(torch.tensor(3.13j))
        attn = score(z)
        self.assertTrue((attn[:, :, 0, 3, 3, 2] > 0.85).all())
        self.assertTrue((attn[:, :, :, 0, 0, 0] == 0).all())
        rot = torch.exp(1j * torch.randn_like(z[:, :1].real))
        torch.testing.assert_close(attn, score(rot * z * 7))
        torch.testing.assert_close(attn, score(z.conj()))
        gate = coordinates(z)[3]
        torch.testing.assert_close(
            (gate * center_attention(attn, gate)).sum((1, 2, 3, 4, 5)),
            torch.zeros(2, dtype=torch.float64),
        )
        self.assertTrue(torch.isfinite(metric(z * 0, torch.ones(2, 3))(z)).all())
        z[:, 2] = 0
        self.assertEqual(score(z).max(), 0.0)
        self.assertEqual(metric(z, torch.ones(2, 3))(z).abs().max(), 0.0)

    def test_causal_controls(self):
        z = torch.ones(1, 4, 3, 6, 4, 4, dtype=torch.complex128)
        z[0, 2, :, 1:3, 1:3, :] *= 1j
        fr = coordinates(z)
        v = relative_venc(torch.ones(1, 3), z)
        rho, gain = torch.tensor(0.95), torch.tensor(0.14)
        before = correction(fr, v, rho, gain)
        shifted = correction(fr, v, rho, gain, "shifted")
        self.assertGreater((before - shifted).abs().max(), 0.01)
        torch.testing.assert_close(shifted, before.roll((3, 2), dims=(-3, -2)))
        torch.testing.assert_close(
            correction(fr, v, rho, gain, "off"), correction(fr, v, rho)
        )

    def test_gradient_and_roi_independence(self):
        batch = synthetic(2, 4, 3, 4, 3, CPU)
        ref = JointUnroll([False, False, True], CONFIG)
        self.assertEqual(
            list(inspect.signature(VelocityUnroll.forward).parameters),
            ["self", "y", "mask", "coils", "rate", "venc"],
        )
        for mode, count in zip(MODES, (1289256, 1289264, 1289256, 1289232)):
            net = VelocityUnroll(mode, CONFIG)
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
            net.base.load_state_dict(ref.base.state_dict())
            with torch.no_grad():
                if mode != "B2g":
                    torch.testing.assert_close(
                        forward(net, batch), ref(*batch["inputs"])
                    )
                if net.logit is not None:
                    net.logit.normal_(0, 0.02)
                if net.flow_gain is not None:
                    net.flow_gain.fill_(-0.06)
                image_only = {"inputs": batch["inputs"], "venc": batch["venc"]}
                torch.testing.assert_close(
                    forward(net, batch), forward(net, image_only)
                )
            # No ROI in this backward pass either.
            pred = net(*batch["inputs"], batch["venc"])
            (pred[-1] - batch["target"]).abs().mean().backward()
            for param in net.parameters():
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
            if net.flow_gain is not None:
                self.assertGreater(net.flow_gain.grad.abs().sum(), 0)
            if net.logit is not None:
                self.assertGreater(net.logit.grad.abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
