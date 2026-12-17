"""Classical BA must recover slightly perturbed synthetic cameras."""
import numpy as np
import torch

from classical_ba import refine
from geometry import so3_exp
from metrics import pair_errors, summarize
from test_deepba import synthetic

g, _ = synthetic(8, 400, 3); rng = np.random.default_rng(0)
R = np.stack([so3_exp(torch.tensor(rng.normal(0, .03, 3))).numpy() @ r for r in g["R"]]); t = g["t"] + rng.normal(0, .03, g["t"].shape)
before = summarize(*pair_errors(R, t, g["R"], g["t"])); b = refine(g, R, t, g["f"] * 1.05, max_err=200)
after = summarize(*pair_errors(b[0], b[1], g["R"], g["t"]))
print("AUC@30 %.1f -> %.1f, max focal error %.2f%%" % (before["AUC@30"], after["AUC@30"], 100 * np.abs(b[2] / g["f"] - 1).max()))
assert after["AUC@30"] > 97
