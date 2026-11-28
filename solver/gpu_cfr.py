"""Vectorized CFR+ over a public betting tree, accelerated with PyTorch (CUDA)."""

import torch

from solver.public_tree import count_nodes, matrix_bytes, to_device


class GPUCFR:
    """Alternating CFR+ over a public tree with private hand-class ranges.

    Each public decision node stores a [n_classes, n_actions] regret tensor and
    an average-strategy tensor. Ranges are [n_classes] vectors. This is the
    standard vectorized CFR formulation for two-player zero-sum poker.
    """

    def __init__(self, root, n0, n1, device="cuda", dtype=torch.float32, r0=None, r1=None):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.dtype = dtype
        self.root = to_device(root, self.device, dtype)
        self.n0 = n0
        self.n1 = n1
        self.regrets = {}
        self.strategy_sum = {}
        self._collect(self.root)
        self.r0 = (
            torch.as_tensor(r0, device=self.device, dtype=dtype)
            if r0 is not None
            else torch.full((n0,), 1.0 / n0, device=self.device, dtype=dtype)
        )
        self.r1 = (
            torch.as_tensor(r1, device=self.device, dtype=dtype)
            if r1 is not None
            else torch.full((n1,), 1.0 / n1, device=self.device, dtype=dtype)
        )

    def _collect(self, node):
        if node.kind == "decision":
            classes = self.n0 if node.player == 0 else self.n1
            actions = len(node.actions)
            if node.key in self.regrets:
                assert self.regrets[node.key].shape == (classes, actions)
            else:
                self.regrets[node.key] = torch.zeros(
                    classes, actions, device=self.device, dtype=self.dtype
                )
                self.strategy_sum[node.key] = torch.zeros(
                    classes, actions, device=self.device, dtype=self.dtype
                )
            for child in node.children:
                self._collect(child)
        elif node.kind == "chance":
            for child in node.children:
                self._collect(child)

    def _regret_matching(self, regrets):
        positive = regrets.clamp_min(0.0)
        total = positive.sum(dim=1, keepdim=True)
        uniform = torch.full_like(regrets, 1.0 / regrets.shape[1])
        return torch.where(total > 0, positive / total.clamp_min(1e-30), uniform)

    def current_strategy(self, key):
        return self._regret_matching(self.regrets[key])

    def average_strategy(self, key):
        return self._regret_matching(self.strategy_sum[key])

    def run(self, iterations):
        with torch.no_grad():
            for _ in range(iterations):
                self._traverse(self.root, self.r0, self.r1, 0)
                self._traverse(self.root, self.r0, self.r1, 1)

    # ---------------------------------------------------------------- updates
    def _traverse(self, node, reach0, reach1, update):
        if node.kind == "fold":
            classes = self.n0 if update == 0 else self.n1
            opponent_reach = reach1 if update == 0 else reach0
            payoff = node.fold_payoff if update == 0 else -node.fold_payoff
            return torch.full(
                (classes,),
                payoff * float(opponent_reach.sum()),
                device=self.device,
                dtype=self.dtype,
            )
        if node.kind == "showdown":
            if update == 0:
                return node.matrix @ reach1
            return -(node.matrix.transpose(0, 1) @ reach0)
        if node.kind == "chance":
            return sum(
                prob * self._traverse(child, reach0, reach1, update)
                for prob, child in zip(node.probs, node.children)
            )

        strategy = self.current_strategy(node.key)
        values = []
        for i, child in enumerate(node.children):
            if node.player == 0:
                values.append(self._traverse(child, reach0 * strategy[:, i], reach1, update))
            else:
                values.append(self._traverse(child, reach0, reach1 * strategy[:, i], update))
        values = torch.stack(values, dim=1)
        if node.player == update:
            node_value = (strategy * values).sum(dim=1)
            self.regrets[node.key] = (
                self.regrets[node.key] + values - node_value[:, None]
            ).clamp_min(0.0)
            own = reach0 if update == 0 else reach1
            self.strategy_sum[node.key] += own[:, None] * strategy
            return node_value
        # The opponent's action probabilities are already in the reach used by
        # the children, so the values are summed rather than weighted again.
        return values.sum(dim=1)

    # ---------------------------------------------------------------- queries
    def average_value(self):
        value = self._average_value(self.root, self.r0, self.r1)
        return float((self.r0 * value).sum())

    def _average_value(self, node, reach0, reach1):
        if node.kind == "fold":
            return torch.full(
                (self.n0,),
                node.fold_payoff * float(reach1.sum()),
                device=self.device,
                dtype=self.dtype,
            )
        if node.kind == "showdown":
            return node.matrix @ reach1
        if node.kind == "chance":
            return sum(
                prob * self._average_value(child, reach0, reach1)
                for prob, child in zip(node.probs, node.children)
            )
        strategy = self.average_strategy(node.key)
        values = []
        for i, child in enumerate(node.children):
            if node.player == 0:
                values.append(self._average_value(child, reach0 * strategy[:, i], reach1))
            else:
                values.append(self._average_value(child, reach0, reach1 * strategy[:, i]))
        values = torch.stack(values, dim=1)
        if node.player == 0:
            return (strategy * values).sum(dim=1)
        return values.sum(dim=1)

    def best_response(self, player):
        value = self._best_response_value(self.root, self.r0, self.r1, player)
        root_range = self.r0 if player == 0 else self.r1
        return float((root_range * value).sum())

    def _best_response_value(self, node, reach0, reach1, me):
        if node.kind == "fold":
            classes = self.n0 if me == 0 else self.n1
            opponent_reach = reach1 if me == 0 else reach0
            payoff = node.fold_payoff if me == 0 else -node.fold_payoff
            return torch.full(
                (classes,),
                payoff * float(opponent_reach.sum()),
                device=self.device,
                dtype=self.dtype,
            )
        if node.kind == "showdown":
            if me == 0:
                return node.matrix @ reach1
            return -(node.matrix.transpose(0, 1) @ reach0)
        if node.kind == "chance":
            return sum(
                prob * self._best_response_value(child, reach0, reach1, me)
                for prob, child in zip(node.probs, node.children)
            )
        strategy = self.average_strategy(node.key)
        values = []
        if node.player == me:
            for child in node.children:
                values.append(self._best_response_value(child, reach0, reach1, me))
            return torch.stack(values, dim=1).max(dim=1).values
        for i, child in enumerate(node.children):
            if node.player == 0:
                values.append(self._best_response_value(child, reach0 * strategy[:, i], reach1, me))
            else:
                values.append(self._best_response_value(child, reach0, reach1 * strategy[:, i], me))
        return torch.stack(values, dim=1).sum(dim=1)

    def exploitability(self):
        return (self.best_response(0) + self.best_response(1)) / 2.0

    def memory_bytes(self):
        tensors = sum(t.numel() * t.element_size() for t in self.regrets.values())
        tensors += sum(t.numel() * t.element_size() for t in self.strategy_sum.values())
        return tensors + matrix_bytes(self.root)

    def stats(self):
        return dict(
            device=str(self.device),
            decision_infosets=len(self.regrets),
            public_nodes=count_nodes(self.root),
            memory_bytes=self.memory_bytes(),
        )
