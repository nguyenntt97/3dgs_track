# SpatialTrackerV2, TAPIP3D & AllTracker: Modern Feed-Forward 3D & Dense Point Trackers

- **Venue / Year:** ICCV 2025 (SpatialTrackerV2, AllTracker) & NeurIPS 2025 (TAPIP3D)
- **Topic:** Scene 04 — Feed-Forward 3D / Dense Point Tracking
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Three complementary 2025 foundation trackers that push zero-shot point tracking to **world-space 3D** (*SpatialTrackerV2*, *TAPIP3D*) and **high-resolution all-pixel density** (*AllTracker*), forming the tracking backbone for decoupled 4DGS pipelines like *TracksTo4DGS*.

## Core Ideas & Architectures
1. **SpatialTrackerV2 (ICCV 2025):**
   - Fully differentiable feed-forward monocular 3D point tracker that cleanly decomposes world-space 3D motion into **scene geometry, camera ego-motion, and pixel-wise 3D object motion**—bypassing slow modular optimization pipelines.
2. **TAPIP3D (NeurIPS 2025):**
   - Lifts 2D video features into a **camera-stabilized persistent 3D feature cloud** and replaces 2D correlation windows with **3D Neighborhood-to-Neighborhood (N2N) attention**, achieving superior long-term 3D tracking robustness under heavy occlusion.
3. **AllTracker (ICCV 2025):**
   - Compact (~16M parameter) dense all-pixel long-range tracker scaling to $768 \times 1024$ resolution across hundreds of frames by blending spatial 2D convolutions with pixel-aligned temporal attention.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | **Yes** | Strong zero-shot tracking across open-world videos and humans. |
| **Real-Time** | Fast (windowed) | Orders of magnitude faster than optimization; SpatialTrackerV2 & AllTracker are lightweight, though full-clip temporal attention is not strictly 1-frame causal. |
| **Multi-View** | Monocular default | Designed for monocular RGB (TAPIP3D's 3D N2N cloud is naturally multi-view compatible). |
| **Depth-Free** | Yes | Works from RGB-only (TAPIP3D also optionally accepts RGB-D for higher accuracy). |
| **Dynamic 3DGS Tracking** | Track backbone | Outputs 2D/3D trajectories; pair with *TracksTo4DGS* for 3DGS rendering. |
| **Human Subject** | General | Template-free tracking of skin, limbs, and loose garments. |

## Strengths & Limitations
- **Strengths:** TAPIP3D's **3D N2N attention** is uniquely strong for surviving self-occlusions; AllTracker provides dense all-pixel supervision/tracks at tiny parameter count (~16M).
- **Limitations:** Standalone trackers (no 3DGS rendering); monocular defaults need multi-view fusion for 360° human capture.

## Relevance to `3dgs_track`
- **TAPIP3D's 3D N2N attention** is a great module for refining 3D Gaussian positions across occlusions in Option 2/3.
- **AllTracker** is ideal for generating **pseudo-ground-truth dense tracks** on multi-view human videos (`MVHumanNet++`) to train a fast feed-forward 4DGS motion head.
