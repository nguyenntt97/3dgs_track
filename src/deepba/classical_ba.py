"""Final classical bundle adjustment on top of DeepBA's poses (Table 4, "post classical BA")."""
import numpy as np
import pycolmap
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def tracks(g, cell=400):
    """Chain pairwise matches into tracks: endpoints snapped to cells of 1/cell image width (paper Appendix C)."""
    pi, pj = g["pairs"][g["pid"]].T; a = g["aspect"]; uv = g["uv"]
    key = lambda c, u: c.astype(np.int64) * 10 ** 8 + (u[:, 0] * cell).astype(np.int64) * 10 ** 4 + (u[:, 1] / a[c] * cell).astype(np.int64)
    k = np.concatenate([key(pi, uv[:, :2]), key(pj, uv[:, 2:])]); cam = np.concatenate([pi, pj]); u = np.concatenate([uv[:, :2], uv[:, 2:]])
    _, first, inv = np.unique(k, return_index=True, return_inverse=True); n = len(first)
    cnt = np.bincount(inv); pos = np.stack([np.bincount(inv, u[:, d]) / cnt for d in (0, 1)], 1); kc = cam[first]; m = len(pi)
    _, lab = connected_components(coo_matrix((np.ones(m), (inv[:m], inv[m:])), (n, n)), directed=False)
    order = np.lexsort((kc, lab)); out = []
    for grp in np.split(order, np.flatnonzero(np.diff(lab[order])) + 1):
        if len(grp) >= 2 and len(np.unique(kc[grp])) == len(grp):           # drop tracks with two points in one image
            out.append((kc[grp], pos[grp]))
    return out


def refine(g, R, t, f, width=1000.0, max_err=20.0, rounds=3):
    """Triangulate with the given cameras, then alternate BA and outlier removal. Returns refined R, t, f."""
    R, t, f = (np.asarray(x, np.float64) for x in (R, t, f)); a = np.asarray(g["aspect"], np.float64); N = len(R)
    s = np.median(np.linalg.norm(t - t.mean(0), axis=1)); t = t / max(s, 1e-9)
    T = [(c, p * np.stack([np.full(len(c), width), width / a[c]], 1)) for c, p in tracks(g)]
    for it in range(rounds):
        P = np.array([np.array([[f[i] * width, 0, width / 2], [0, f[i] * width, width / a[i] / 2], [0, 0, 1]]) @ np.c_[R[i], t[i]] for i in range(N)])
        rec = pycolmap.Reconstruction()
        for i in range(N):
            cam = pycolmap.Camera(model="SIMPLE_PINHOLE", width=int(width), height=int(round(width / a[i])),
                                  params=[f[i] * width, width / 2, width / a[i] / 2], camera_id=i + 1)
            rec.add_camera_with_trivial_rig(cam)
        obs, pts = [[] for _ in range(N)], []
        for c, p in T:
            A = np.concatenate([p[:, :1] * P[c, 2] - P[c, 0], p[:, 1:] * P[c, 2] - P[c, 1]])
            X = np.linalg.svd(A)[2][-1]
            if abs(X[3]) < 1e-9:
                continue
            X = X / X[3]; h = P[c] @ X
            err = np.linalg.norm(h[:, :2] / h[:, 2:] - p, axis=1)
            if (h[:, 2] <= 0).any() or err.max() > max_err / 2 ** it:
                continue
            el = []
            for ci, pi in zip(c, p):
                el.append((ci + 1, len(obs[ci]))); obs[ci].append(pi)
            pts.append((X[:3], el))
        if len(pts) < 30:
            return None
        for i in range(N):
            im = pycolmap.Image(name=str(i), points2D=pycolmap.Point2DList([pycolmap.Point2D(p) for p in obs[i]]), camera_id=i + 1, image_id=i + 1)
            rec.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(R[i]), t[i]))
        for X, el in pts:
            rec.add_point3D(X, pycolmap.Track([pycolmap.TrackElement(*e) for e in el]))
        opt = pycolmap.BundleAdjustmentOptions()
        opt.refine_focal_length, opt.refine_principal_point, opt.refine_extra_params, opt.print_summary = True, False, False, False
        opt.ceres.loss_function_type, opt.ceres.loss_function_scale = pycolmap.LossFunctionType.CAUCHY, 1.0
        cfg = pycolmap.BundleAdjustmentConfig()
        for i in range(N):
            cfg.add_image(i + 1)
        cfg.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
        pycolmap.create_default_bundle_adjuster(opt, cfg, rec).solve()
        M = np.array([rec.images[i + 1].cam_from_world().matrix() for i in range(N)]); R, t = M[:, :, :3], M[:, :, 3]
        f = np.array([rec.cameras[i + 1].params[0] / width for i in range(N)])
    return R, t, f
