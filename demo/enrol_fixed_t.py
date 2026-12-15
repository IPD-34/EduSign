"""enrol_pilot.fit and enrol_pilot.apply with ONE change: the temperature is T = exp(tau), tau a free scalar
initialised to 0 (so T starts at 1, as before), instead of a free T that can become zero or negative.
Everything else is copied from enrol_pilot.py as it is (optimiser, lr, steps, penalty). Not run on its own:
enrol_g1_fixed_t.py and enrol_sweep_fixed_t.py import it and call install(), which replaces pilot.fit and pilot.apply
(so pilot.choose_lambda and enrol_g1.run_draw use the fixed fit); each fit's T is recorded and asserted to be > 0.
    python demo/enrol_fixed_t.py     prints the diff of the copy against the original source lines.
"""
import difflib
import inspect
import sys
from pathlib import Path
sys.dont_write_bytecode = True
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO))
import numpy as np
import torch
import enrol_pilot as pilot
from enrol_pilot import LR, STEPS

original_fit, original_apply = pilot.fit, pilot.apply
RECORD = []                                     # T of every fit made through install()'s fit


def fit(fc, feats, labels, lam):
    """s, b, T fitted on these clips only."""
    s = torch.ones(256, requires_grad=True)
    b = torch.zeros(256, requires_grad=True)
    tau = torch.zeros((), requires_grad=True)
    optimiser = torch.optim.Adam([s, b, tau], lr=LR)
    for _ in range(STEPS):
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(fc(feats * s + b) / torch.exp(tau), labels) \
            + lam * (((s - 1) ** 2).sum() + (b ** 2).sum())
        loss.backward()
        optimiser.step()
    return s.detach(), b.detach(), torch.exp(tau.detach())


def apply(fc, feats, s, b, T):
    with torch.no_grad():
        return (fc(feats * s + b) / T).numpy()


def checked_fit(fc, feats, labels, lam):
    s, b, T = fit(fc, feats, labels, lam)
    t = float(T)
    assert t > 0 and np.isfinite(t), f"fitted T is not positive: {t}"
    RECORD.append(t)
    return s, b, T


def install():
    pilot.fit, pilot.apply = checked_fit, apply


def source_diff():
    out = []
    for name, old, new in (("fit", original_fit, fit), ("apply", original_apply, apply)):
        a, b = inspect.getsource(old).splitlines(), inspect.getsource(new).splitlines()
        out += list(difflib.unified_diff(a, b, f"enrol_pilot.{name} (original)", f"enrol_fixed_t.{name} (copy)", lineterm="", n=0))
        if a == b:
            out.append(f"enrol_pilot.{name}: the copy is identical to the original source lines")
    return out


if __name__ == "__main__":
    print("\n".join(source_diff()))
