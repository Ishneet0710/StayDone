"""A shared predictor of ordered two-skill success, operating on causal features.

Axes are layout N, successor G, action option K, policy draw S.
Only history, goals, queued controls and known schedule enter forward().
"""
import torch
from torch import nn
from torch.nn import functional as F

from options import FINISH, NATIVE, WAIT


class Handoff(nn.Module):
    def __init__(self, obs_dim, goal_dim, control_dim, width=128):
        super().__init__()
        self.history = nn.GRU(obs_dim, width, batch_first=True)
        self.goal = nn.Linear(goal_dim, width)
        self.step = nn.GRUCell(control_dim, width)
        self.settle = nn.Sequential(nn.Linear(width + 1, width), nn.SiLU(),
                                    nn.Linear(width, width))
        self.valid = nn.Linear(width, 1)
        self.success = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(),
                                     nn.Linear(width, 1))

    def wait(self, state, ticks):
        # The hold target will be read at hold onset, so we cannot use it here.
        time = ticks.to(state.dtype)[:, None] / 25
        return state + time * self.settle(torch.cat((state, time), dim=-1))

    def forward(self, history, goals, controls, remaining, idle):
        """History [N,T,D], goals [N,G,E], controls [N,L,C] with right padding.

        remaining is the executable prefix length in controls. idle counts the
        scheduled slots from DONE (inclusive) to the next policy query.
        """
        n = history.size(0)
        if (remaining.shape != (n,) or idle.shape != (n,) or controls.size(0) != n
                or goals.size(0) != n or goals.ndim != 3 or controls.ndim != 3):
            raise ValueError("invalid batch")
        if (remaining.is_floating_point() or idle.is_floating_point()
                or (remaining < 0).any() or (remaining > controls.size(1)).any()
                or (idle < 1).any() or (idle + remaining > 25).any()):
            raise ValueError("invalid scheduled durations")
        h = self.history(history)[1][-1]
        moving = h
        for i in range(controls.size(1)):
            active = (remaining > i)[:, None]
            u = torch.where(active, controls[:, i], 0.0)
            moving = torch.where(active, self.step(u, moving), moving)
        states = torch.stack((h, self.wait(h, remaining), moving,
                              self.wait(moving, idle)), dim=1)
        valid = self.valid(states).squeeze(-1)
        goal = self.goal(goals)
        s, g = torch.broadcast_tensors(states[:, None], goal[:, :, None])
        b = self.success(torch.cat((s, g, s * g), dim=-1)).squeeze(-1)
        q = valid.sigmoid()[:, None, :] * b.sigmoid()
        return valid, b, q


def objective(outputs, valid, ordered, contrast=1.0):
    """valid [N,K], ordered [N,S,G,K]. Invalid transfers are never B negatives."""
    a, b, q = outputs
    if (valid.shape != a.shape or ordered.ndim != 4 or
            ordered.shape[1] == 0 or ordered[:, 0].shape != q.shape):
        raise ValueError("label axes do not match")
    if (not ((valid == 0) | (valid == 1)).all() or
            not ((ordered == 0) | (ordered == 1)).all() or
            (ordered > valid[:, None, None, :]).any()):
        raise ValueError("invalid ordered labels")
    v = valid.to(a.dtype)
    y = ordered.to(b.dtype).mean(dim=1)
    first = F.binary_cross_entropy_with_logits(a, v)
    second = (F.binary_cross_entropy_with_logits(b, y, reduction="none")
              * v[:, None, :]).mean()
    # Estimate the conditional effect among valid handoffs. Use the B
    # probability, so the auxiliary term cannot distort the A head.
    e = b.sigmoid() - y
    d = e[..., FINISH] - e[..., WAIT]
    both = v[:, FINISH] * v[:, WAIT]
    interaction = ((d - d.mean(dim=1, keepdim=True)).square().mean(1) * both).mean()
    return first + second + contrast * interaction


def decide(q, margin=0.0):
    """Use the native schedule unless the best alternative clears its margin."""
    if margin < 0 or not torch.isfinite(q).all():
        raise ValueError("invalid scores or margin")
    best, indices = q.max(dim=-1)
    return torch.where(best > q[..., NATIVE] + margin, indices, NATIVE)
