"""Planning problems for the slow instrument: targets with their own processes and noise, and how a dose is scored."""
from dataclasses import dataclass

import torch

from digital_twin import execute, v2
from process_model import ProcessModel
from robust_solver import expected_iou
from sparse_dose import lowest_dose, writing_bounds

SLOW = v2.Instrument(min=0.1)
LOW = lowest_dose(SLOW)  # 1.333: the smallest dose the slow instrument writes
HIGH = float(writing_bounds(torch.ones(1, 1, dtype=torch.float64), SLOW)[1].max())


@dataclass
class Problem:
    """Targets (n, 80, 80), a process with one value per layout, and the noise the planner is told."""

    target: torch.Tensor
    process: dict
    noise: torch.Tensor
    names: list

    def __len__(self):
        return len(self.target)

    def model(self, dtype=torch.float32):
        return ProcessModel(**{k: v.to(dtype) for k, v in self.process.items()})

    def subset(self, index):
        index = torch.as_tensor(index, device=self.target.device)
        return Problem(self.target[index], {k: v[index] for k, v in self.process.items()}, self.noise[index], [self.names[i] for i in index.tolist()])

    def chunks(self, size):
        """The problem in parts of at most `size` layouts, in order."""
        for start in range(0, len(self), size):
            yield self.subset(range(start, min(start + size, len(self))))

    def to(self, device):
        return Problem(self.target.to(device), {k: v.to(device) for k, v in self.process.items()}, self.noise.to(device), self.names)

    @staticmethod
    def join(*parts):
        return Problem(torch.cat([p.target for p in parts]), {k: torch.cat([p.process[k] for p in parts]) for k in parts[0].process},
                       torch.cat([p.noise for p in parts]), [name for p in parts for name in p.names])


def written(dose):
    """Delivered by the slow instrument, in 64-bit."""
    return execute(dose.double(), SLOW)


@torch.no_grad()
def score(problem, dose):
    """Per layout: IoU without noise, expected IoU under the planner's noise, writing time, points. All in 64-bit."""
    run = written(dose)
    exposure = problem.model(torch.float64)(run.delivered)
    target = problem.target.double()
    printed, wanted = exposure >= 1, target > 0
    iou = (printed & wanted).sum((-2, -1)) / (printed | wanted).sum((-2, -1)).clamp(min=1)
    return dict(iou=iou, expected=expected_iou(exposure, target, problem.noise.double()), time_us=run.time_us, points=run.points.double())
