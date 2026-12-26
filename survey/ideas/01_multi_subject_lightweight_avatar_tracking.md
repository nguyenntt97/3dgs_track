# Idea 01: Multi-Subject Dynamic Tracking & Lightweight 3D Gaussian Avatar Correction

> **Core Idea:** Track **multiple** dynamic human subjects simultaneously across multi-view RGB streams and continuously **correct/update** each subject's stateful 3D Gaussian avatar in a **lightweight, real-time** manner—without per-frame heavy BA, without per-frame full-avatar re-decoding, and without depth sensors.

---

## 1. Why Multi-Subject + Lightweight Correction Is Hard
Extending single-subject 4DGS tracking to **multiple interacting humans** introduces four compounding bottlenecks:
1. **Compute Scaling with $N$ Subjects:** Running a full feed-forward 3DGS decoder or dense pointmap transformer per person per frame breaks the $\le 33\text{ ms}$ budget as soon as $N \ge 2\text{–}3$.
2. **Inter-Subject & Self-Occlusion:** In multi-person scenes, Subject A frequently occludes Subject B in a subset of camera views. Purely Eulerian or short-horizon velocity trackers (*NoPo4D*, *4DGT*) suffer identity swaps, ghosting, or disappearing limbs.
3. **Static Background vs. Multiple Dynamic Actors:** Camera pose / scene geometry estimation (e.g., VGGT) gets corrupted if moving humans dominate attention (*PAGE-4D*, *MegaSaM*), while each person's local motion must be isolated cleanly.
4. **Canonical Avatar Drift & Imperfect Init:** A canonical avatar initialized at $t=0$ (*HumanGS*, *LHM++*) has errors from initial pose/shape mismatch, unseen backside regions, loose clothing dynamics, and lighting/SH changes as the person moves and turns.

---

## 2. Core Theoretical Design

### Principle A: Shared Multi-View Perception + Per-Subject Stateful 3D Avatars
Instead of running $N$ separate networks, **share the expensive 2D/3D visual backbone once per frame across all $V$ views**, and maintain a lightweight **stateful 3D Gaussian avatar bank** $\{\mathcal{G}_1, \dots, \mathcal{G}_N\}$:
* **Static Scene & Camera Grounding (Amortized):**
  * At $t=0$ (and asynchronously on keyframes if cameras move), run **VGGT + motion-masked BA** (*MegaSaM* / *PAGE-4D* dynamic masking + *DeepBA* / *DMap* / *GGPT* grounding) to lock camera extrinsics, intrinsics, and world scale while ignoring moving humans.
* **Shared Per-Frame Feature Extraction:**
  * Run one lightweight ViT/CNN encoder over the $V$ incoming RGB frames at time $t$ (plus optional *VGGT4D* / *PAGE-4D* foreground masks) to produce multi-view feature maps $\{\mathbf{F}_v^{(t)}\}_{v=1}^V$.

### Principle B: Decoupled Kinematic Tracking + Sparse Residual Avatar Correction
Each subject $i \in \{1, \dots, N\}$ is represented as a **stateful canonical 3DGS avatar** anchored to a parametric rig (MHR from *Fast SAM 3D Body* or SMPL-X as in *HumanGS*):
1. **Zero-Drift Kinematic Driving (L3):**
   * *Fast SAM 3D Body* (or multi-view batched pose head) estimates each subject's live skeletal pose $\theta_i^{(t)}$ in world space, maintaining persistent subject IDs via 3D bounding-box / joint Hungarian matching across frames.
   * **LBS warping** moves $\mathcal{G}_i$ to frame $t$ with **zero network calls** and zero long-term drift, even when a subject is occluded in half the cameras.
2. **Lightweight 3D Avatar Correction (Where the Magic Happens):**
   Rather than regenerating Gaussians every frame, apply **three ultra-lightweight correction mechanisms**:
   * **Visibility- & Confidence-Gated Back-Projection Update (for newly seen regions):**
     Project subject $i$'s warped Gaussians into the $V$ views. Track per-Gaussian observation confidence $c_{i,k}$. Only when a Gaussian is **newly disoccluded** (e.g., subject turns around to show their back) or has low confidence do we sample $\mathbf{F}_v^{(t)}$ at its 2D projections to update its canonical color/SH and scale/opacity via a tiny EMA or gated MLP.
   * **Sparse Control-Node / Residual Offset Correction (for loose cloth & init errors):**
     Instead of predicting per-pixel or per-Gaussian corrections (hundreds of thousands of points), maintain $K \approx 512\text{–}2{,}048$ sparse 3D control nodes (or rig-vertex clusters) per subject. Query projected multi-view features $\mathbf{F}_v^{(t)}$ at those $K$ 3D locations (inspired by *D4RT* query decoding + *GGPT* 3D point-transformer residuals) to predict lightweight $(\Delta \mathbf{x}, \Delta \mathbf{q})$ deformations, interpolated to nearby Gaussians via k-NN / skinning weights.
   * **Render-and-Compare Photometric/Silhouette Residual (optional fast 1-step):**
     Because 3DGS rasterization (*RaDe-GS* / *gsplat*) takes ~2–4 ms for all $N$ subjects together, we can compare the rendered multi-view silhouettes/RGB against observed views to **gate** where correction is needed—skipping updates on already-converged body parts and focusing compute only on high-error regions (e.g., swinging sleeves, hands, hair).

### Principle C: Handling Multi-Subject Interactions & Occlusions
* **3D-Aware View Weighting:** When Subject A occludes Subject B in camera $v$, Subject B's depth is behind Subject A's rendered/rig depth in view $v$. Weight multi-view feature sampling by **visibility** $w_{i,v} \in [0, 1]$ from the joint multi-subject depth buffer so occluded views never corrupt Subject B's avatar appearance or residual offsets!
* **Shared Rasterization:** All $N$ subjects' Gaussians live in the same BA-grounded world frame and are rasterized in **one single 3DGS pass**, naturally resolving inter-subject depth ordering and mutual occlusion.

---

## 3. Connection to Existing Survey & Workspace Components

| Component | Role in Idea 01 | Source / Reference |
| :--- | :--- | :--- |
| **Camera & World Grounding** | $t=0$ / async pose + scale lock without moving-human corruption | `vggt`, `src/ba_sync.py`, `src/deepba/` (*DeepBA*), *GGPT*, *MegaSaM*, *PAGE-4D* |
| **Multi-Subject Kinematic Driver** | Fast RGB-only per-subject rig recovery (MHR / SMPL-X) | `third_party/sam-3d-body` (*Fast SAM 3D Body*) |
| **Canonical Avatar Init** | Single-pass depth-free canonical 3DGS per detected subject | *HumanGS*, *LHM++*, *RoGSplat* |
| **Candidate Live Driver (to benchmark)** | Query the $K$ canonical control nodes directly in each view, then fuse across views | *NLF* vs. *Fast SAM 3D Body*; see [candidate ranking](../human_recon/02_canonical_correspondence/canonical_correspondence_line.md) |
| **Amodal Canonical & Descriptor Grounding** | Async (5–10 Hz) canonical re-anchoring after *self*-occlusion, without a test-time rig. Not for inter-subject occlusion. | *Dense4D* (code pending) or `third_party/CEFFYL` retrained on humans |
| **Lightweight Correction** | Sparse 3D query/control-node residual $(\Delta\mathbf{x}, \Delta\mathbf{q})$ + confidence-gated SH/opacity update | *D4RT* (query decoding), *GGPT* (3D residual), *ReMemSplat* / *VACC* (memory/confidence gating) |
| **Joint Multi-Subject Render** | Single-pass multi-view rasterization + visibility mask for occlusion-safe feature sampling | `third_party/RaDe-GS` |
| **Training / Eval Data** | Multi-view clothed humans + SMPL-X + masks (can composite/augment multi-subject or eval on *ActorsHQ* / *Panoptic*) | `MVHumanNet++` ([mvhumannet_dataloader.ipynb](../../experiments/human_avatar/studies/mvhumannet/mvhumannet_dataloader.ipynb)) |

---

## 4. Open Questions to Explore Next
1. **Pose Association & Multi-Person Scaling:** How to run *Fast SAM 3D Body* across $N$ subjects in $<12\text{ ms}$? (e.g., shared backbone features + RoI-aligned per-subject crop heads batched across subjects and views).
2. **Correction Frequency vs. Drift:** Can residual cloth offsets $(\Delta\mathbf{x}, \Delta\mathbf{q})$ run at full 30 FPS while canonical SH/appearance refinement runs asynchronously every $k$ frames (e.g., 5–10 Hz) on newly disoccluded Gaussians?
3. **Template-Free Fallback for Props:** If a subject holds a prop or wears a very loose coat/dress, should we attach a small set of *D4RT*-tracked / *TracksTo4DGS*-style free-floating anchor Gaussians outside the rig?
4. **Training Objective:** Can we train the lightweight corrector purely with multi-view photometric + silhouette + temporal smoothness losses on `MVHumanNet++` (and synthetic multi-subject composites) without needing 3D ground-truth cloth trajectories?
