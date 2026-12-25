"""Stateful 3D rig skinning via local vertex/triangle tangent frames.

Works uniformly across SMPL, SMPL-X, and SAM 3D Body's Momentum Human Rig (MHR)
without requiring per-frame network calls or external skinning libraries.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply quaternions in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3, 3) rotation matrices to unit quaternions (w, x, y, z)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    q = torch.zeros(*R.shape[:-2], 4, dtype=R.dtype, device=R.device)

    c0 = trace > 0.0
    if c0.any():
        s = torch.sqrt((trace[c0] + 1.0).clamp(min=1e-8)) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (R[c0, 2, 1] - R[c0, 1, 2]) / s
        q[c0, 2] = (R[c0, 0, 2] - R[c0, 2, 0]) / s
        q[c0, 3] = (R[c0, 1, 0] - R[c0, 0, 1]) / s

    c1 = (~c0) & (R[..., 0, 0] > R[..., 1, 1]) & (R[..., 0, 0] > R[..., 2, 2])
    if c1.any():
        s = torch.sqrt((1.0 + R[c1, 0, 0] - R[c1, 1, 1] - R[c1, 2, 2]).clamp(min=1e-8)) * 2.0
        q[c1, 0] = (R[c1, 2, 1] - R[c1, 1, 2]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (R[c1, 0, 1] + R[c1, 1, 0]) / s
        q[c1, 3] = (R[c1, 0, 2] + R[c1, 2, 0]) / s

    c2 = (~c0) & (~c1) & (R[..., 1, 1] > R[..., 2, 2])
    if c2.any():
        s = torch.sqrt((1.0 + R[c2, 1, 1] - R[c2, 0, 0] - R[c2, 2, 2]).clamp(min=1e-8)) * 2.0
        q[c2, 0] = (R[c2, 0, 2] - R[c2, 2, 0]) / s
        q[c2, 1] = (R[c2, 0, 1] + R[c2, 1, 0]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (R[c2, 1, 2] + R[c2, 2, 1]) / s

    c3 = (~c0) & (~c1) & (~c2)
    if c3.any():
        s = torch.sqrt((1.0 + R[c3, 2, 2] - R[c3, 0, 0] - R[c3, 1, 1]).clamp(min=1e-8)) * 2.0
        q[c3, 0] = (R[c3, 1, 0] - R[c3, 0, 1]) / s
        q[c3, 1] = (R[c3, 0, 2] + R[c3, 2, 0]) / s
        q[c3, 2] = (R[c3, 1, 2] + R[c3, 2, 1]) / s
        q[c3, 3] = 0.25 * s

    return F.normalize(q, dim=-1)


def compute_vertex_frames(vertices: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-vertex orthonormal local frames (T, B, N) and vertex normals.

    Args:
        vertices: (N_v, 3) mesh vertices
        faces: (N_f, 3) triangle indices

    Returns:
        frames: (N_v, 3, 3) orthonormal basis [T, B, N] as columns
        normals: (N_v, 3) unit vertex normals
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    fn = torch.cross(e1, e2, dim=-1)

    v_norm = torch.zeros_like(vertices)
    v_tan = torch.zeros_like(vertices)
    for k in range(3):
        v_norm.index_add_(0, faces[:, k], fn)
    # Accumulate a consistent tangent edge per vertex
    v_tan.index_add_(0, faces[:, 0], e1)
    v_tan.index_add_(0, faces[:, 1], v2 - v1)
    v_tan.index_add_(0, faces[:, 2], v0 - v2)

    N = F.normalize(v_norm, dim=-1, eps=1e-8)
    # Orthogonalize tangent against normal
    T = v_tan - (v_tan * N).sum(dim=-1, keepdim=True) * N
    # Fallback for degenerate vertices
    deg = T.norm(dim=-1) < 1e-6
    if deg.any():
        alt = torch.tensor([1.0, 0.0, 0.0], device=vertices.device, dtype=vertices.dtype).expand_as(N[deg])
        alt2 = torch.tensor([0.0, 1.0, 0.0], device=vertices.device, dtype=vertices.dtype).expand_as(N[deg])
        use_alt2 = (N[deg, 0].abs() > 0.9).unsqueeze(-1)
        ref = torch.where(use_alt2, alt2, alt)
        T[deg] = ref - (ref * N[deg]).sum(dim=-1, keepdim=True) * N[deg]
    T = F.normalize(T, dim=-1, eps=1e-8)
    B = F.normalize(torch.cross(N, T, dim=-1), dim=-1, eps=1e-8)
    frames = torch.stack([T, B, N], dim=-1)  # (N_v, 3, 3)
    return frames, N


def skin_canonical_gaussians(
    canon_local_offsets: torch.Tensor,
    canon_local_rot_quat: torch.Tensor,
    parent_vertex_idx: torch.Tensor,
    target_vertices: torch.Tensor,
    target_frames: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp canonical vertex-anchored Gaussians to a target mesh state in O(N_g).

    Args:
        canon_local_offsets: (N_g, 3) offsets in parent vertex local (T, B, N) frame
        canon_local_rot_quat: (N_g, 4) local quaternion (w, x, y, z) in parent frame
        parent_vertex_idx: (N_g,) long indices into target_vertices
        target_vertices: (N_v, 3) current deformed mesh vertices
        target_frames: (N_v, 3, 3) current per-vertex [T, B, N] frames

    Returns:
        xyz_world: (N_g, 3)
        rot_world_quat: (N_g, 4)
    """
    v_pos = target_vertices[parent_vertex_idx]           # (N_g, 3)
    v_R = target_frames[parent_vertex_idx]               # (N_g, 3, 3)
    xyz_world = v_pos + torch.bmm(v_R, canon_local_offsets.unsqueeze(-1)).squeeze(-1)
    v_quat = rotmat_to_quat(v_R)
    rot_world_quat = F.normalize(quat_mul(v_quat, canon_local_rot_quat), dim=-1)
    return xyz_world, rot_world_quat


_SUBDIV_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def get_subdivision_topology(faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build and cache 1x midpoint-subdivision topology for a triangle mesh.

    Splits every triangle (a, b, c) into 4 sub-triangles using unique undirected edge midpoints.
    For SMPL (6,890 verts, 13,776 faces), yields 27,554 verts and 55,104 faces.

    Returns:
        e0: (N_e,) long endpoint vertex indices
        e1: (N_e,) long endpoint vertex indices
        faces_sub: (4 * N_f, 3) long subdivided triangle indices
    """
    dev = faces.device
    n_v = int(faces.max().item()) + 1
    n_f = int(faces.shape[0])
    key = (n_v, n_f, str(dev), int(faces[0, 0].item()), int(faces[-1, -1].item()))
    cached = _SUBDIV_CACHE.get(key)
    if cached is not None:
        return cached

    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    edges_raw = torch.stack([
        torch.stack([torch.minimum(a, b), torch.maximum(a, b)], dim=-1),
        torch.stack([torch.minimum(b, c), torch.maximum(b, c)], dim=-1),
        torch.stack([torch.minimum(c, a), torch.maximum(c, a)], dim=-1),
    ], dim=1).reshape(-1, 2)  # (3*N_f, 2)

    edge_keys = edges_raw[:, 0] * n_v + edges_raw[:, 1]
    uniq_keys, inv = torch.unique(edge_keys, sorted=True, return_inverse=True)
    e0 = torch.div(uniq_keys, n_v, rounding_mode="floor")
    e1 = uniq_keys % n_v

    inv3 = inv.view(n_f, 3)
    mab = n_v + inv3[:, 0]
    mbc = n_v + inv3[:, 1]
    mca = n_v + inv3[:, 2]

    faces_sub = torch.cat([
        torch.stack([a, mab, mca], dim=-1),
        torch.stack([b, mbc, mab], dim=-1),
        torch.stack([c, mca, mbc], dim=-1),
        torch.stack([mab, mbc, mca], dim=-1),
    ], dim=0).contiguous()

    _SUBDIV_CACHE[key] = (e0, e1, faces_sub)
    return e0, e1, faces_sub


def subdivide_mesh(vertices: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU 1x midpoint mesh subdivision (<0.1 ms with cached topology)."""
    e0, e1, faces_sub = get_subdivision_topology(faces)
    mid_verts = 0.5 * (vertices[e0] + vertices[e1])
    verts_sub = torch.cat([vertices, mid_verts], dim=0)
    return verts_sub, faces_sub
