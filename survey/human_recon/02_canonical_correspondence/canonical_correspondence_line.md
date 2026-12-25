# CEFFYL's Line of Work: Canonical-Shape Correspondence, and the Best Candidates for `3dgs_track`

- **Topic:** Human 02 — Canonical-space correspondence (bridges Human 01 body priors and Scene 04 tracking)
- **Checked:** 2026-12-23, against the arXiv papers linked below. Speeds are the authors' own numbers on different hardware; nothing here has been run in this repo.
- **Link back:** [Topic README](../../scene_recon/04_3d_tracking_and_online_baselines/README.md) | [CEFFYL note](./ceffyl.md) | [Idea 01](../../ideas/01_multi_subject_lightweight_avatar_tracking.md)

## Verdict

**CEFFYL is the right idea but not the best model for us.** It runs at about 5 FPS, is trained on animals, and does not reliably handle occlusion by *other* objects. Use this line as follows:

| Rank | Candidate | Role in `3dgs_track` | Why | Main blocker |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **NLF** | Live driver: locate canonical control points in every frame | Only human method here with real-time numbers; code and models are out | Single-view, body only (no cloth), models are non-commercial |
| **2** | **Dense4D** | Offline teacher now; async re-association later | Human-specific, template-free, covers clothing and hair; strongest human tracking result here | Code not released yet; 974M parameters; processes whole clips |
| **3** | **MV-TAP** | Cloth and prop tracks across cameras | Natively multi-view, needs no depth, MIT-licensed code with weights | 2D output; needs each query in all views; no speed found |
| **4** | **CEFFYL retrained on humans** | Async canonical re-anchoring | Code is in [third_party/CEFFYL](../../../third_party/CEFFYL); 12 h on one H100 | ~5 FPS; human transfer is untested |

**Tele360** is not a correspondence method, but it is the closest real-time competitor and should be a baseline (see below).

## The Line of Work

### Direct ancestry
| Work | What it adds | Speed | Limits for us |
| :--- | :--- | :--- | :--- |
| DensePose-CSE (NeurIPS 2020) | Pixel → learned embedding on a class template | Not checked | Visible surface only |
| [**DualPM**](https://arxiv.org/abs/2412.04464) (CVPR 2025) | Posed + canonical point maps; **amodal** layers | ~1.2 FPS* | Single frame; quadrupeds |
| [**PointSt3R**](https://arxiv.org/abs/2510.26443) (WACV 2026) | Same first author as CEFFYL: tracking as pairwise 3D-grounded matching (MASt3R fine-tune) | 1.7 s per 16 frames (CoTracker3: 0.3 s) | No shape model; weak over long motion |
| [**CEFFYL**](https://arxiv.org/abs/2612.11240) (Dec 2026) | Query/target pair → shared amodal canonical space + descriptors | **~5 FPS*** | Animals; needs SAM3 masks; self-occlusion only |

\* Read off the log-scale plot in CEFFYL Fig. 7, so approximate.

What CEFFYL's ablations tell us:
- **Canonical 3D is the active ingredient:** descriptors alone drop from 63.4 to 44.9 on Horse10 and from 62.3 to 50.1 on Showground ($\delta_{avg}$).
- **Descriptors are a small refinement:** +1.2 / +0.5 points over canonical nearest-neighbour matching.
- **Compact memory tokens beat global attention:** 62.2 vs. 59.8 on Horse10.
- **Keep DINOv2 frozen:** full fine-tuning drops Showground from 62.3 to 45.3.

### Human equivalents
| Work | Mapping | Clothing | Multi-view | Speed |
| :--- | :--- | :---: | :---: | :--- |
| [**NLF**](https://arxiv.org/abs/2407.07532) (NeurIPS 2024) | Canonical body point → 3D position | No | No (batch the views) | **79 FPS** single / **410 FPS** batched (NLF-S); 41 / 109 (NLF-L), RTX 3090 |
| [**Dense4D**](https://arxiv.org/abs/2610.22325) (Oct 2026) | Pixel → that person's reference-time 3D surface | **Yes, plus hair** | Untested | 100 frames in 4.7 s, 300 in 36.6 s (forward pass, GH200) |
| [**Proteus**](https://arxiv.org/abs/2611.40830) (Nov 2026) | Pixel → SMPL-X template coordinates, incl. garments | Partly (no skirts, dresses, long coats) | No | SMPL-X fitting 146 ms per image, RTX 3090 |
| [**HART**](https://arxiv.org/abs/2509.26621) (2025) | Point maps + body correspondences → mesh, SMPL-X, 3DGS | Yes | **Yes, uncalibrated** | Not stated; no temporal model |
| [**GenFusion**](https://arxiv.org/abs/2603.28997) (ICLR 2026) | Live frame → progressively updated canonical space | Partly | No | ~1 FPS (L40) |

### General trackers and real-time human 3DGS
| Work | Relevance | Speed | Verdict |
| :--- | :--- | :--- | :--- |
| [**MV-TAP**](https://arxiv.org/abs/2512.02006) (CVPR 2026) | Cross-view attention over synchronized cameras | Not found | **Candidate** for cloth/props |
| [**MVTracker**](https://arxiv.org/abs/2508.21060) (ICCV 2025) | Multi-view 3D tracks in world space | 7.2 FPS, excluding depth estimation | **Reject:** needs depth input |
| [**V-DPM**](https://arxiv.org/abs/2601.09499) (CVPR 2026) | VGGT adapted to dynamic point maps | Not found | **Reject for humans:** 16.9 AJ vs. Dense4D's 38.4 |
| [**Tele360**](https://arxiv.org/abs/2609.15032) (Sep 2026) | 4–6 unposed RGB cameras → 2K human 3DGS | **35.4 ms** per frame (6 views, RTX 5090) | **Baseline:** per-frame, so no Gaussian identity |
| [**HiReFF**](https://arxiv.org/abs/2606.29333) (Jun 2026) | 4 uncalibrated views → 2K human 3DGS video | 3.0 FPS (RTX 4090) | **Reject:** too slow |

## Why This Ranking

### 1. NLF: CEFFYL's mapping, run in the direction we need
CEFFYL maps every pixel *to* canonical space, then searches. NLF takes chosen canonical points and returns their 3D positions. Idea 01 already keeps $K$ canonical control nodes, so NLF answers our question directly and skips the dense decode and the search.

- **Budget:** at the reported batched rate, 4 views of one person cost about 10 ms (4 / 410 FPS). Three people in 4 views cost about 29 ms, still above Idea 01's 12 ms target. These are extrapolations from an RTX 3090.
- **Against the current driver:** our notes list *Fast SAM 3D Body* at ~65 ms per frame, already over a 33–50 ms budget. Accuracy between the two has not been compared.
- **What we must add:** multi-view fusion with known cameras, temporal filtering, and cloth residuals. NLF treats people independently, and heavily overlapping people remain hard for it.

### 2. Dense4D: the human CEFFYL
It scores 38.4 AJ on Panoptic Studio humans, against 17.0 for the next best method (TAPIP3D). Its reference-time surface error on 4D-DRESS is 0.86 cm, against 2.31 cm for V-DPM.

- It uses the VGGT-Ω architecture and weights, which we already have in `third_party/vggt_omega`.
- Its reference is *that person's own surface* at one time, not a shared template. That suits a per-subject avatar bank.
- Per-frame cost rises with clip length (47 ms at 100 frames, 122 ms at 300), and it is not causal. Use it to make pseudo-labels for the residual head.
- Self-contact can make matches ambiguous, and absolute scale is not recovered.

### 3. MV-TAP: its main weakness is one we can avoid
MV-TAP needs each query point given in every view, which its authors call impractical. We can supply that: project the canonical Gaussians into all calibrated cameras. Triangulating its 2D tracks then gives 3D residual targets. On Harmony4D (interacting people) it only ties the best single-view tracker, TAPNext: 42.6 vs. 42.7 AJ and 74.9 vs. 74.6 $\delta_{avg}$. So test it before committing.

### 4. Human CEFFYL: worth training only if the others fall short
`MVHumanNet++` SMPL-X fits could supply canonical point maps, but only for the body, not loose garments. Proteus-style registered clothed meshes would be better supervision. The speed problem would remain, so it fits the 5–10 Hz path rather than the frame loop.

## Proposed Pipeline Change (Idea 01)

1. **Every frame:** NLF at the control nodes in all views → multi-view fusion → LBS + node positions.
2. **Every frame, high-error regions only:** sparse cloth residuals.
3. **Async, 5–10 Hz:** canonical re-anchoring (Dense4D once released, or human CEFFYL).
4. **Offline:** Dense4D and MV-TAP tracks as pseudo-labels for the residual head.

**Do not rely on this line for identity across people.** CEFFYL states it cannot reliably handle occlusion by other objects. Keep the 3D joint matching and joint depth buffer from Idea 01.

## Next Experiments
1. **NLF vs. Fast SAM 3D Body** on `MVHumanNet++`: joint/vertex error and ms per frame on our RTX 5090, for 1–3 people and 4–6 views. *This decides the driver.*
2. **MV-TAP with projected queries** on loose-clothing sequences: track error and latency.
3. **Tele360 as the baseline to beat:** match its frame rate while adding persistent Gaussian IDs. Code availability not confirmed.
4. **Dense4D** when code appears: measure two-frame (reference + current) latency and accuracy, which the paper does not report.

## Open Items
- License: `third_party/CEFFYL` has no top-level license file. NLF code is MIT, but its models are for non-commercial research.
- MARCO, GeoAware-SC, OmniX, DensePose-CSE and 4RC appear only as baselines in the papers above; they were not reviewed separately.
