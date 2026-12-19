"""Corrected PreGAN+ schedule selection for live, feasibility-constrained slots."""

import torch
import torch.nn.functional as functional


def _feasible_schedule(scores, feasible):
    if scores.shape != feasible.shape or not torch.isfinite(scores).all():
        raise ValueError("Expected finite scores for each task and host slot")
    host_slots = scores.masked_fill(~feasible, -torch.inf).argmax(dim=1)
    return functional.one_hot(host_slots, num_classes=scores.shape[1]).to(scores.dtype)


@torch.no_grad()
def select_schedule(gobi_scores, feasible, anomaly_scores, prototypes, generator, discriminator):
    """Return feasible destination slots and whether the discriminator chose the GAN.

    The first score from the discriminator represents the GOBI schedule and the
    second represents the generated candidate. Train the port discriminator on
    the same constrained schedules it will receive at decision time.
    """
    if gobi_scores.ndim != 2 or feasible.dtype != torch.bool or feasible.shape != gobi_scores.shape:
        raise ValueError("Expected task-by-host scores and a Boolean feasibility mask")
    task_count, host_count = gobi_scores.shape
    if not task_count or not host_count or not feasible.any(dim=1).all():
        raise ValueError("Every active task must have a feasible destination")
    if anomaly_scores.shape != (host_count, 2) or prototypes.shape != (host_count, 2):
        raise ValueError("Expected binary anomaly scores and two prototype coordinates per host")
    if not torch.isfinite(anomaly_scores).all() or not torch.isfinite(prototypes).all():
        raise ValueError("Non-finite encoder observation")

    gobi_schedule = _feasible_schedule(gobi_scores, feasible)
    anomalous = anomaly_scores.argmax(dim=1) == 1
    if not anomalous.any():
        return gobi_schedule.argmax(dim=1), False

    embedding = prototypes.masked_fill(~anomalous[:, None], 0)
    generated = _feasible_schedule(generator(embedding, gobi_schedule), feasible)
    preference = discriminator(gobi_schedule, generated)
    if preference.shape != (2,) or not torch.isfinite(preference).all():
        raise ValueError("Expected finite GOBI and GAN scores from the discriminator")
    use_generated = bool(preference[1] >= preference[0])
    selected = generated if use_generated else gobi_schedule
    return selected.argmax(dim=1), use_generated
