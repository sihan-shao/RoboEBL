"""The fast route's network: for every pixel, whether to write a point there (a logit) and with which dose.
Its weights are checkpoints/next/m2_unet_m_gh_s*.pt. (network.py is the first phase's dose predictor.)

Inputs, all mapped back through the process (as in network.py):
    the target shifted against the drift (row by row if it creeps), blurred by the core and by the halo,
    the core width and backscatter share, the noise the planner is told,
    and one physics residual: where the official start 1.6 * target misses,
    mapped back through the adjoint. It shows where the halo piles up.
"""
import torch
from torch import nn

from network import Residual
from problems import HIGH, LOW
from process_model import mid_field_drift, shifted_blur

CHANNELS_IN = 7
ARCHITECTURES = {"unet_m": dict(channels=32, coarse=64, fine_blocks=(1,), coarse_blocks=(1, 2, 4, 2), decode_blocks=(1,), fine=8)}  # by the name stored in a checkpoint


class PointNet(nn.Module):
    """Two scales: a fine path at 40 x 40 (pixels grouped 2 x 2) for thin features, a coarse path at 20 x 20 with
    more channels, a skip between them, and a full-resolution head whose output corrects the coarse logit and dose."""

    def __init__(self, channels, coarse, fine_blocks, coarse_blocks, decode_blocks, fine, pitch=0.5):
        super().__init__()
        self.pitch = pitch
        self.stem = nn.Conv2d(CHANNELS_IN * 4, channels, 3, padding=1)
        self.encode = nn.Sequential(*(Residual(channels, d) for d in fine_blocks))
        self.down = nn.Conv2d(channels, coarse, 3, stride=2, padding=1)
        self.middle = nn.Sequential(*(Residual(coarse, d) for d in coarse_blocks))
        self.fuse = nn.Conv2d(coarse + channels, channels, 1)
        self.decode = nn.Sequential(*(Residual(channels, d) for d in decode_blocks))
        self.head = nn.Conv2d(channels, (2 + fine) * 4, 3, padding=1)
        self.refine = nn.Sequential(nn.Conv2d(2 + fine + CHANNELS_IN, fine, 3, padding=1), nn.SiLU(), nn.Conv2d(fine, 2, 3, padding=1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def features(self, target, process, noise, model):
        back = lambda sigma, drift=process, **how: shifted_blur(target, drift, sigma / self.pitch, **how)
        sharp = torch.full_like(process["core"], 0.6 * self.pitch)
        flat = lambda value: value[:, None, None].expand_as(target)
        sign = 2 * target - 1
        residual = model.adjoint(sign * (sign * (1 - model(1.6 * target))).clamp(min=0))  # one hinge step from the official start
        halo = back(process["halo"], mid_field_drift(process))  # the wide halo only feels the average drift
        return torch.stack([back(sharp), back(process["core"], astigmatism=process.get("astigmatism")), 2 * halo, 2 * residual,
                            flat(4 * (process["core"] - 1.1)), flat(10 * (process["fraction"] - 0.18)), flat(20 * (noise - 0.06))], 1)

    def forward(self, target, process, noise, model):
        """Returns (logit, dose): write where logit > 0, with dose in [LOW, HIGH]."""
        full = self.features(target, process, noise, model)
        x = nn.functional.pixel_unshuffle(full, 2)
        with torch.autocast(target.device.type, torch.bfloat16, enabled=self.training and target.is_cuda):
            skip = self.encode(self.stem(x.contiguous(memory_format=torch.channels_last)))
            up = nn.functional.interpolate(self.middle(self.down(skip)), scale_factor=2, mode="nearest")
            x = nn.functional.pixel_shuffle(self.head(self.decode(self.fuse(torch.cat([up, skip], 1)))), 2)
            x = x[:, :2] + self.refine(torch.cat([x, full.to(x.dtype)], 1))
        x = x.to(target.dtype)
        logit, raw = x[:, 0], x[:, 1]
        dose = LOW + (HIGH - LOW) * torch.sigmoid(raw + 1.5)  # starts near the top of the range, where good solutions sit
        return logit, dose

    @staticmethod
    def proposal(logit, dose):
        return torch.where(logit > 0, dose, torch.zeros_like(dose))


def load(path, device):
    saved = torch.load(path, weights_only=True, map_location=device)
    net = PointNet(**ARCHITECTURES[saved["arch"]]).to(device)
    net.load_state_dict(saved["model"])
    return net.eval()
