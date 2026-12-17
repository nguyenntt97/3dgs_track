"""RRA / RTA / AUC@30 over all image pairs of a scene (paper Appendix B.1)."""
import numpy as np


def pair_errors(R, t, Rg, tg):
    """World->camera poses. Returns rotation and translation-direction errors (deg) of all i<j pairs."""
    R, t, Rg, tg = (np.asarray(x, np.float64) for x in (R, t, Rg, tg))
    i, j = np.triu_indices(len(R), 1)
    def rel(R, t):
        Q = R[j] @ R[i].transpose(0, 2, 1)
        return Q, t[j] - np.einsum("nab,nb->na", Q, t[i])
    (Q, u), (Qg, ug) = rel(R, t), rel(Rg, tg)
    eR = np.degrees(np.arccos(np.clip((np.einsum("nab,nab->n", Q, Qg) - 1) / 2, -1, 1)))
    n = np.linalg.norm(u, axis=1) * np.linalg.norm(ug, axis=1)
    et = np.degrees(np.arccos(np.clip((u * ug).sum(1) / np.maximum(n, 1e-12), -1, 1)))
    bad = ~np.isfinite(eR) | ~np.isfinite(et) | (n < 1e-12)
    eR[bad] = et[bad] = np.inf
    return eR, et


def summarize(eR, et):
    """AUC is the exact integral of the step curve A(tau) on [0, 30]."""
    m = np.maximum(eR, et)
    return {"RRA@15": 100 * np.mean(eR < 15), "RTA@15": 100 * np.mean(et < 15),
            "AUC@30": 100 * np.mean(np.clip(1 - m / 30, 0, 1))}
