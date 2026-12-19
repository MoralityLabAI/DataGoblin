"""Matched graph recurrence, predictive heads and causal intervention sites."""

import torch
import torch.nn.functional as F
from torch import nn

NODES = 8
OBJECTIVES = ("terminal", "exact", "mode", "marginal", "shared", "path", "bpd", "ectl")
FEEDBACKS = ("direct", "rectified", "damping")


def feedback(kind, visits):
    if kind == "direct" or visits == 1:
        return (1.0,) * visits
    rlt = tuple(1 / remaining for remaining in range(visits, 0, -1))
    if kind == "rectified":
        return rlt
    if kind == "damping":
        return (sum(rlt[:-1]) / (visits - 1),) * (visits - 1) + (1.0,)
    raise ValueError(f"unknown feedback {kind}")


def subset(batch, idx):
    return {key: value[idx] for key, value in batch.items()}


def blend(state, endpoint, alpha):
    return state + alpha * (endpoint - state)


def gather(state, indices):
    return state.gather(2, indices[..., None].expand_as(state))


def loss(logits, target):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))


class MechanismModel(nn.Module):
    def __init__(self, width, rank, answer_visits):
        super().__init__()
        self.width = width
        self.answer_visits = answer_visits
        self.initial = nn.Linear(2, width)
        self.transport = nn.GRUCell(2 * width + 2, width)
        self.answer = nn.GRUCell(width, width)
        self.readout = nn.Linear(width, 1)
        self.mode = nn.Linear(width, 2)
        self.marginal = nn.Linear(width + 2, 1)
        self.correction = nn.Sequential(nn.Linear(2 * width + 2, rank), nn.SiLU(), nn.Linear(rank, 1))

    def native(self, batch, depth, transport_feedback, answer_feedback, edit=None):
        batch_size = len(batch["start"])
        starts = F.one_hot(batch["start"], NODES).float()
        marks = batch["marks"].float()
        initial = torch.tanh(self.initial(torch.stack((starts, marks), dim=-1)))
        state = initial[:, None].expand(-1, 4, -1, -1)
        inverse = batch["inv"][:, :, None].expand(-1, -1, 4, -1)
        marks = marks[:, None, :, None].expand(-1, 4, -1, -1)
        states = []
        actions = batch["actions"]
        coefficients = feedback(transport_feedback, actions.shape[-1])
        for visit, alpha in enumerate(coefficients):
            actual = actions[:, :, visit].float()
            controls = actual.new_tensor([0.5, 0.0]).expand(batch_size, -1)
            action = torch.cat((controls, actual), dim=1)[:, :, None, None].expand_as(marks)
            incoming = [gather(state, inverse[:, i]) for i in range(2)]
            source = torch.cat((*incoming, action, marks), dim=-1)
            proposal = self.transport(source.flatten(0, 2), state.flatten(0, 2)).reshape_as(state)
            state = blend(state, proposal, alpha)
            if edit is not None and visit == depth - 1 and edit[0] == "transport":
                state = torch.cat((state[:, :2], edit[1](state[:, 2:])), dim=1)
            states.append(state)
        transport = torch.stack(states, dim=2)
        source = transport[:, 2:, -1]
        answer = source
        if edit is not None and edit[0] == "answer":
            answer = edit[1](answer)
        answers = []
        for alpha in feedback(answer_feedback, self.answer_visits):
            proposal = self.answer(source.flatten(0, 2), answer.flatten(0, 2)).reshape_as(answer)
            answer = blend(answer, proposal, alpha)
            answers.append(answer)
        return {
            "terminal": self.readout(answer).squeeze(-1),
            "transport": transport,
            "visits": self.readout(transport[:, 2:]).squeeze(-1),
            "answer_states": torch.stack(answers, dim=2),
            "anchor": states[depth - 1],
        }

    def objectives(self, batch, output, depth, projection):
        anchor = output["anchor"]
        base = anchor[:, :1].expand(-1, 2, -1, -1)
        shared = anchor[:, 1:2].expand_as(base)
        path = anchor[:, 2:]
        query = batch["actions"][:, :, None, -2:].float().expand(-1, -1, NODES, -1)
        marginal = self.marginal(torch.cat((base, query), dim=-1))
        target = batch["nodes"][:, :, -1]
        terminal = loss(output["terminal"], target)
        exact = loss(output["visits"][:, :, :-1], batch["nodes"][:, :, :-1])
        # Pool across nodes so mode supervision cannot provide the true node as model input.
        mode_logits = self.mode(output["transport"][:, 2:, :depth].mean(dim=-2))
        mode = loss(mode_logits, batch["modes"][:, :, :depth])
        shared_future, path_future, bpd_future = [
            loss((marginal + self.correction(torch.cat((base, state, query), dim=-1))).squeeze(-1), target)
            for state in (shared, path, path @ projection)
        ]
        return torch.stack((
            terminal, exact, mode, loss(marginal.squeeze(-1), target),
            shared_future, path_future, bpd_future, path_future,
        ))

    def remove_auxiliaries(self):
        del self.mode
        del self.marginal
        del self.correction
