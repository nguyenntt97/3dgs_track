# Ideas: human avatar

| ID | Idea | Problem | Status | Cheapest test | Study |
| :--- | :--- | :--- | :--- | :--- | :--- |
| H-I1 | Canonical avatar on a body rig, plus a small correction from the live images ("Option 1") | H-P2 | testing | Correction on against off, same cameras | option1_avatar |
| H-I2 | Match with RoMa v2 or DMap instead of SIFT to get the cameras | H-P1 | open | Count tracks and score cameras on one frame, no training | option1_avatar, step 2 |
| H-I3 | Drive the avatar with Fast SAM 3D Body | H-P3 | open | Joint error against the dataset fits on one subject | option1_avatar, step 4 |
| H-I4 | Score tracking on body-surface points | H-P4 | open | Run it on the existing pilot models | option1_avatar, step 1 |
| H-I5 | Track several people with a shared image encoder and one avatar each | H-P5 | open | Two subjects composited into one scene | [full note](../../survey/ideas/01_multi_subject_lightweight_avatar_tracking.md) |
| H-I6 | Export the rig and its motion to a simulator, and check foot sliding and floor contact | H-P6 | open | Replay one dataset sequence | – |
| H-I7 | Register a person once as an avatar, then use its fixed bone lengths and visible parts to estimate pose, distance and identity | H-P3, H-P4, H-P7 | open | Distance error with the person's bone lengths against a generic body, on legs-only crops | [owner_model_tracking](studies/owner_model_tracking/PLAN.md) |

**Suggested order:** H-I4 first, so that later changes are judged on tracking too. Then H-I2, whose pilot groups in
[dmap_vs_ggpt](../static_scene/studies/dmap_vs_ggpt/README.md) already include people. H-I5 waits until one person works.

Other system designs (Options 2 and 3, without a body model) are described in the [survey](../../survey/human_recon/README.md).
