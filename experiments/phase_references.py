"""Optional command supervision during on-policy refinement of the integrated K1 model."""
import torch

from k1_course.integration_ppo import to_student


class PhaseReferences:
    """Frozen teachers provide PPO loss targets on current observations only."""

    def __init__(self, baseline, alignment, approach_only=False):
        self.baseline = baseline
        self.alignment = alignment
        self.approach_only = approach_only

    @torch.no_grad()
    def apply(self, batch):
        obs = batch["policy"]
        assert obs.shape[1] == 32
        use_alignment = obs[:, 29].bool()
        if self.approach_only:
            # Last four physical features before CP are local ball xy and goal xy.
            use_alignment &= obs[:, 24:26].norm(dim=1) >= .90
        reference = self.baseline(batch)
        if use_alignment.any():
            reference[use_alignment] = self.alignment({"policy": obs[use_alignment]})
        batch["reference"].copy_(to_student(reference, 1., 1.))
        batch["teach"].fill_(1.)
        return batch



def teacher_weight(additional_update):
    """Full command supervision for 100 updates, then a linear fade to zero."""
    if additional_update <= 100:
        return 1.0
    return max(0.0, (200 - additional_update) / 100.0)
