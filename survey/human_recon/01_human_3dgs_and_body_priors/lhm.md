# LHM & LHM++: Large Animatable Human Reconstruction Models

- **Venue / Year:** 2025–2026 (arXiv / OpenReview)
- **Topic:** Human 01 — Generalizable / Pose-Free Human 3DGS
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Large-scale feed-forward transformer models that reconstruct **animatable 3D Gaussian human avatars** in seconds directly from single or sparse **pose-free / uncalibrated** RGB images.

## Core Idea & Architecture
- **LHM (2025):** Uses a **Multimodal Body-Head Transformer (MBHT)** with a head-feature pyramid encoder to fuse structural human priors with image tokens, decoding canonical 3DGS avatars with sharp facial and clothing details in seconds.
- **LHM++ (2026):** Extends LHM to **pose-free, casually captured multi-view images** (no camera calibration required) via an Encoder-Decoder Point-Image Transformer coupled with a lightweight 3D-aware neural animation renderer.
- **Zero-Shot Animation:** Once the canonical 3DGS avatar is predicted, it is immediately animatable via skeletal driving (SMPL-X / LBS).

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | **Yes** | Large-scale pretraining yields strong in-the-wild generalization. |
| **Real-Time** | Fast init + RT anim | Avatar creation in seconds; real-time animation & rendering once initialized. |
| **Multi-View** | Yes (LHM++) | Supports single or sparse **pose-free** multi-view inputs. |
| **Depth-Free** | **Yes** | RGB-only, camera-free, depth-free. |
| **Dynamic 3DGS Tracking** | Canonical + LBS | Persistent Gaussian identities tied to the canonical avatar rig; does not track live non-rigid cloth physics from video. |
| **Human Subject** | **Yes** | Purpose-built for photorealistic full-body humans + faces. |

## Strengths & Limitations
- **Strengths:** Completely pose-free and depth-free; preserves fine facial/clothing detail; strong zero-shot generalization.
- **Limitations:** Designed as an "reconstruct once, animate synthetically" avatar generator rather than a live multi-view *non-rigid cloth/hair tracker* that updates from every incoming video frame.

## Relevance to `3dgs_track`
Shows how to build a **pose-free canonical human 3DGS initializer** without camera calibration—combining LHM++'s canonical initialization with a live per-frame multi-view residual updater bridges avatar generation into true live dynamic tracking.
