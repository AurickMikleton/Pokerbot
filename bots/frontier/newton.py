"""Damped Newton-CG and Armijo line search using Hessian-vector products."""

import torch
from torch.nn.utils import parameters_to_vector


def conjugate_gradient(matvec, gradient, max_steps, has_time):
    direction = torch.zeros_like(gradient)
    residual = gradient.clone()
    search = residual
    residual_sq = residual.dot(residual)
    tolerance_sq = 1e-10 * residual_sq

    for _ in range(max_steps):
        if residual_sq <= tolerance_sq or not has_time():
            break
        product = matvec(search)
        curvature = search.dot(product)
        if not torch.isfinite(curvature) or curvature <= 0:
            break

        alpha = residual_sq / curvature
        direction = direction + alpha * search
        residual = residual - alpha * product
        next_residual_sq = residual.dot(residual)
        if not torch.isfinite(next_residual_sq):
            break
        search = residual + (next_residual_sq / residual_sq) * search
        residual_sq = next_residual_sq

    return direction


def newton_direction(params, loss_fn, damping, cg_steps, has_time):
    loss = loss_fn()
    gradient = parameters_to_vector(
        torch.autograd.grad(loss, params, create_graph=True)
    )
    g = gradient.detach()
    if not torch.isfinite(loss) or not torch.isfinite(g).all():
        raise FloatingPointError("Nonfinite loss or gradient")

    def matvec(v):
        hv = torch.autograd.grad(
            gradient, params, grad_outputs=v, retain_graph=True
        )
        return parameters_to_vector(hv).detach() + damping * v

    direction = conjugate_gradient(matvec, g, cg_steps, has_time)
    if not torch.isfinite(direction).all() or g.dot(direction) <= 0:
        direction = g
    return loss.item(), g, direction


def set_parameters(params, vector):
    offset = 0
    for param in params:
        end = offset + param.numel()
        param.copy_(vector[offset:end].view_as(param))
        offset = end


@torch.no_grad()
def line_search(params, loss_fn, old_loss, g, direction, lr, has_time):
    slope = g.dot(direction).item()
    if not torch.isfinite(direction).all() or not 0 < slope < float("inf"):
        return old_loss, False, 0.0, 0

    old = parameters_to_vector(params).detach()
    step = lr
    trials = 0
    accepted = False
    try:
        for trial in range(12):
            if not has_time():
                break
            proposed = old - step * direction
            trials += 1
            if torch.isfinite(proposed).all():
                set_parameters(params, proposed)
                candidate = loss_fn().item()
                if (
                    candidate < old_loss
                    and candidate <= old_loss - 1e-4 * step * slope
                    and has_time()
                ):
                    accepted = True
                    return candidate, True, step, trial
            step *= 0.5
    finally:
        if not accepted and trials:
            set_parameters(params, old)
    return old_loss, False, 0.0, trials
