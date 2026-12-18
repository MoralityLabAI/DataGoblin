"""Mechanism checks, local physical sensitivity and held-out gradient prognosis."""

import copy
import math

import torch
import torch.nn.functional as F
from model import loss, subset


def native(model, batch, depth, clocks, edit=None):
    return model.native(batch, depth, *clocks, edit)


def branch_read_gradient(model, batch, depth, clocks):
    result = native(model, batch, depth, clocks)
    top = result["terminal"].topk(2).values
    margin = (top[..., 0] - top[..., 1]).sum()
    gradient, = torch.autograd.grad(margin, result["anchor"])
    return gradient[:, 2:].detach()


def bpd_projection(model, batch, depth, clocks, rank):
    # Label-free terminal-margin sensitivity in the actual physical boundary coordinates.
    gradient = branch_read_gradient(model, batch, depth, clocks).flatten(0, 2).double()
    covariance = gradient.T @ gradient / len(gradient)
    _, vectors = torch.linalg.eigh(covariance)
    basis = vectors[:, -rank:].float()
    return basis @ basis.T


def prediction_stats(logits, target):
    correct = logits.argmax(-1) == target
    return {
        "accuracy": float(correct.float().mean()),
        "paired_accuracy": float(correct.all(dim=1).float().mean()),
        "nll": float(loss(logits, target)),
    }


def fit_mode_probe(train_state, train_modes):
    flat = train_state.flatten(0, 1).double()
    labels = train_modes.flatten().double()
    design = torch.cat((flat, torch.ones(len(flat), 1, dtype=flat.dtype)), dim=1)
    ridge = torch.eye(design.shape[-1], dtype=flat.dtype) * 0.01
    return torch.linalg.solve(design.T @ design + ridge, design.T @ (2 * labels - 1)).float()


def probe_metrics(train_states, test_states, train_targets, test_targets):
    metrics, directions = [], []
    for visit in range(train_states.shape[2]):
        weights = fit_mode_probe(train_states[:, :, visit], train_targets[:, :, visit])
        logits = (test_states[:, :, visit] @ weights[:-1] + weights[-1]) * 2
        nll = float(F.binary_cross_entropy_with_logits(logits, test_targets[:, :, visit].float()))
        metrics.append({
            "accuracy": float(((logits > 0) == test_targets[:, :, visit].bool()).float().mean()),
            "unconditional_probe_nll": nll,
        })
        directions.append(F.normalize(weights[:-1], dim=0))
    return metrics, directions


def dose_edits(state, direction, seed):
    shifted = state.flip(1)
    sibling_delta = shifted - state
    projection = (state @ direction).unsqueeze(-1) * direction
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(state.shape, generator=generator)
    noise = F.normalize(noise.flatten(-2), dim=-1).reshape_as(state)

    def norm(value):
        return value.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)

    return {
        "sibling_swap": shifted,
        "mode_ablation": state - projection,
        "swap_dose_random": state + noise * norm(sibling_delta),
        "ablation_dose_random": state + noise * norm(projection),
    }


@torch.no_grad()
def evaluate(model, probe, test, depth, clocks, seed):
    result = native(model, test, depth, clocks)
    calibration = native(model, probe, depth, clocks)
    train_transport = calibration["transport"][:, 2:].mean(dim=-2)
    test_transport = result["transport"][:, 2:].mean(dim=-2)
    visits, directions = probe_metrics(train_transport, test_transport, probe["modes"], test["modes"])
    answer_probes, _ = probe_metrics(
        calibration["answer_states"].mean(dim=-2),
        result["answer_states"].mean(dim=-2),
        probe["modes"][:, :, -1:].expand(-1, -1, model.answer_visits),
        test["modes"][:, :, -1:].expand(-1, -1, model.answer_visits),
    )
    # Conditional prediction among balanced siblings: remove the pair-specific intercept.
    # log(2)-NLL is a variational lower bound for this paired finite sampling design.
    scores = test_transport[:, :, depth - 1] @ directions[depth - 1]
    p = scores - scores.mean(dim=1, keepdim=True)
    cmi_bound = math.log(2) - float(
        F.binary_cross_entropy_with_logits(2 * p, test["modes"][:, :, depth - 1].float())
    )
    target = test["nodes"][:, :, -1]
    interventions = {}
    for site, state, direction in (
        ("transport", result["anchor"][:, 2:], directions[depth - 1]),
        ("answer", result["transport"][:, 2:, -1], directions[-1]),
    ):
        interventions[site] = {}
        for name, edited in dose_edits(state, direction, seed).items():
            logits = native(model, test, depth, clocks, (site, lambda _state, value=edited: value))["terminal"]
            interventions[site][name] = {
                "original": prediction_stats(logits, target),
                "swapped": prediction_stats(logits, test["swapped"]) if site == "transport" else None,
                "rms_state_dose": float((edited - state).square().mean().sqrt()),
            }
    stripped = copy.deepcopy(model)
    stripped.remove_auxiliaries()
    head_removed_logits = native(stripped, test, depth, clocks)["terminal"]
    return {
        "terminal": prediction_stats(result["terminal"], target),
        "before_answer_refinement": prediction_stats(result["visits"][:, :, -1], target),
        "answer_refinement": [
            prediction_stats(model.readout(state).squeeze(-1), target)
            for state in result["answer_states"].unbind(dim=2)
        ],
        "transport_mode_probe": visits,
        "answer_mode_probe": answer_probes,
        "paired_mode_cmi_lower_bound_nats": cmi_bound,
        "interventions": interventions,
        "native_logits_equal_after_physical_head_removal": torch.equal(result["terminal"], head_removed_logits),
    }


def gradient_prognosis(model, train, test, candidates, depth, clocks, rank, virtual_lr):
    """Score with label-free sensitivity before measuring actual held-out SGD gain."""
    trial = subset(train, candidates)
    scores = branch_read_gradient(model, trial, depth, clocks).square().mean(dim=(1, 2, 3)).sqrt().tolist()
    with torch.no_grad():
        baseline = float(loss(native(model, test, depth, clocks)["terminal"], test["nodes"][:, :, -1]))
    results = []
    identity = torch.eye(model.width)
    for index, sensitivity in zip(candidates, scores, strict=True):
        fitted = copy.deepcopy(model)
        example = subset(train, [index])
        outputs = native(fitted, example, depth, clocks)
        objective = fitted.objectives(example, outputs, depth, identity)
        gradients = torch.autograd.grad(objective[0] + 0.5 * objective[5], fitted.parameters(), allow_unused=True)
        with torch.no_grad():
            norm = sum(float(g.square().sum()) for g in gradients if g is not None) ** 0.5
            for param, gradient in zip(fitted.parameters(), gradients, strict=True):
                if gradient is not None:
                    param.add_(gradient, alpha=-virtual_lr)
            after = float(loss(native(fitted, test, depth, clocks)["terminal"], test["nodes"][:, :, -1]))
        results.append({"sensitivity": sensitivity, "gradient_norm": norm, "gain_nats": baseline - after})
    concordant = discordant = 0
    for i, left in enumerate(results):
        for right in results[:i]:
            product = (left["sensitivity"] - right["sensitivity"]) * (left["gain_nats"] - right["gain_nats"])
            concordant += product > 0
            discordant += product < 0
    comparable = concordant + discordant
    return {
        "rank": rank,
        "candidates": results,
        "rank_concordance": concordant / comparable if comparable else None,
        "comparable_candidate_pairs": comparable,
    }
