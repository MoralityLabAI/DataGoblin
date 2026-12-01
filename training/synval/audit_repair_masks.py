"""Verify exact curriculum masks at several continuation budgets."""

import torch
from repair import ARMS, BATCH, MIX, mask_for, steps_for


def main():
    cases = 0
    for steps in (8, 16, 40, 80, 320):
        for arm in ARMS:
            gen = torch.Generator().manual_seed(77)
            counts = []
            for j in range(steps_for(arm, steps)):
                mask = mask_for(arm, j, steps_for(arm, steps), gen)
                assert mask.shape == (BATCH, 4) and mask[:, 3].all()
                if arm == "spread":
                    assert sorted(mask.sum(1).tolist()) == [2] * 32 + [3] * 32
                if arm in ("uniform", "sham"):
                    assert sorted(mask.sum(1).tolist()) == [1] * 32 + [4] * 32
                counts.append(int(mask.sum()))
            if arm in MIX or arm.endswith("_labels"):
                assert sum(counts) == steps * BATCH * 5 // 2
            if arm in ("ramp_up", "ramp_down"):
                assert all(a + b == 5 * BATCH for a, b in zip(counts, counts[::-1], strict=True))
                assert counts == sorted(counts, reverse=arm == "ramp_down")
            cases += 1
    print(f"PASS: {cases} mask/budget cases")


if __name__ == "__main__":
    main()
