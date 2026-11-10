"""Damped Newton-CG optimizer for a scalar loss closure."""

import torch
from torch.nn import functional as F

if __package__:
    from .newton import line_search, newton_direction
else:
    from newton import line_search, newton_direction


def always_has_time():
    return True


class Hessian:
    def __init__(self, model, lr=1.0, damping=1.0, cg_steps=5):
        self.model = model
        self.lr = lr
        self.damping = damping
        self.cg_steps = cg_steps
        self.params = tuple(p for p in model.parameters() if p.requires_grad)
        self.state = {}

    def step(self, images, labels):
        return self.step_closure(lambda: F.cross_entropy(self.model(images), labels))

    @torch.enable_grad()
    def step_closure(self, loss_fn, *, has_time=always_has_time):
        self.state = {}
        if not has_time():
            return None, False
        old, g, direction = newton_direction(
            self.params, loss_fn, self.damping, self.cg_steps, has_time
        )
        loss, ok, alpha, trials = line_search(
            self.params, loss_fn, old, g, direction, self.lr, has_time
        )
        direction_norm = direction.norm().item()
        self.state = dict(
            step_size=alpha,
            backtracks=trials,
            pre_step_loss=old,
            direction_norm=direction_norm,
            update_norm=alpha * direction_norm,
        )
        return loss, ok
