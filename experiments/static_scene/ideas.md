# Ideas: static scene

| ID | Idea | Problem | Status | Cheapest test | Study |
| :--- | :--- | :--- | :--- | :--- | :--- |
| S-I1 | Give repeated GoPro frames their real capture time | S-P1 | adopted | – | preprocessing_benchmark, V1 |
| S-I2 | Start the solver from the gyro offset | S-P1 | adopted | – | preprocessing_benchmark, V2. Not yet the default in code |
| S-I3 | Pick sharper GoPro frames or drop blurred ones | S-P3 | rejected | No better than dropping as many at random | preprocessing_benchmark, V3 and V5 |
| S-I4 | Model the Quest rolling shutter | S-P2 | testing | Three seeds against Q | quest_refinement, R |
| S-I5 | Solve a free pose for every training image | S-P2 | testing | Three seeds against Q | quest_refinement, F |
| S-I6 | Start from DMap's dense poses and points | S-P2 | testing | Three seeds against Q | quest_refinement, D |
| S-I7 | Match GoPro colors to the Quest before training | S-P3 | open | One data copy, three trainings, about 50 minutes. **Not approved** | – |
| S-I8 | Mask screens and glass in training | S-P4 | open | Score only the masked and neighbouring areas | – |
| S-I9 | Extract a mesh and check its size against known lengths | S-P5 | open | Measure a few objects in the room by hand and compare | – |
| S-I10 | Add a short recording at robot height | S-P6 | open | 20 to 30 low photos: register them, then score the current model on them | – |
| S-I11 | Clean the model, or repair low renders with a diffusion model and train on them | S-P6 | testing | Difix on renders: no PSNR gain, invents surfaces, not adopted. Difix3D: one room only, undecided. Cleaning the model is now S-I13 | robot_height_views |
| S-I12 | Segment furniture and replace it with complete 3D assets | S-P6 | open | Count how many never-seen pixels lie on a few movable objects | – |
| S-I13 | Remove stray Gaussians or correct their depth, then add low photos | S-P6 | adopted in part | Removing them improves the floor map (D2, adopted). Correcting depth (C2) works better but fails the image guard, decision open. Low photos on top help images, not geometry (F2) | geometry_pipeline |
| S-I14 | Choose each module of the pipeline by geometry: cameras, starting points, depth guidance, cleanup, backbone | S-P2, S-P5, S-P6 | testing | All stages tested in four rooms. Still to do: laser-scan dataset, own room (issue #6) | geometry_pipeline |

**Suggested order:** finish S-I4 to S-I6, since their inputs are ready. Then S-I7, because it tests the leading open explanation for S-P3.
S-I9 can start as soon as the target of S-P5 is agreed.
