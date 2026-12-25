# NoPo4D: No Pose, No Problem in 4D — Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos

- **Venue / Year:** NeurIPS 2026 (`arXiv:2605.22190`, Politecnico di Milano & ETH Zurich)
- **Code:** `github.com/bralani/NoPo4D`
- **Topic:** Scene 03 — Feed-Forward 4D Gaussian Splatting
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
The first feed-forward 4DGS framework that jointly handles **dynamic content, multi-view videos, unknown camera poses, and zero depth/3D-motion labels** using optical-flow-supervised velocity decomposition.

## Core Idea & Architecture
- **Joint Unposed Multi-View 4D Prediction:** Built on a pretrained visual geometry backbone, it predicts camera poses, geometry, static 3DGS attributes, and asymmetric forward/backward dynamic Gaussian velocities in a single forward pass.
- **Velocity Decomposition (Depth-Free Motion Supervision):** Splits 3D Gaussian motion into **2D image-plane shifts** and **ray-depth adjustments**, allowing the model to be supervised directly by pseudo-ground-truth 2D optical flow and multi-view photometric losses instead of costly 3D scene flow or depth-sensor GT.
- **Optional Refinement:** Works purely zero-shot in one feed-forward pass, with an optional fast post-optimization step if maximum fidelity is needed.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Single feed-forward pass on unseen multi-view dynamic videos. |
| **Real-Time** | Fast feed-forward | Orders of magnitude faster than optimization; single forward pass per clip. |
| **Multi-View** | **Yes** | Explicitly engineered for unposed multi-view video inputs. |
| **Depth-Free** | **Yes** | No depth sensor at inference and no 3D depth/flow GT required for motion supervision. |
| **Dynamic 3DGS Tracking** | Yes (velocity) | Predicts forward/backward 3D Gaussian velocities (short-horizon). |
| **Human Subject** | General | Template-free; handles humans and arbitrary moving objects. |

## Strengths & Limitations
- **Strengths:** Closest template-free match to our exact problem formulation (**multi-view + unposed + depth-free + feed-forward dynamic 3DGS**).
- **Limitations:** Short-horizon velocity prediction does not guarantee drift-free persistent Gaussian identities over long occlusions; not natively causal/streaming for infinite videos.

## Relevance to `3dgs_track`
**Must-study reference for Option 2.** Its optical-flow-supervised velocity decomposition is directly usable for training a depth-free motion head on `MVHumanNet++` without needing 3D scene-flow ground truth.
