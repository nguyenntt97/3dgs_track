# MVHumanNet dataloader

[Notebook](mvhumannet_dataloader.ipynb) that loads extracted MVHumanNet subjects: images, masks, cameras, keypoints and body fits. It documents
the folder layout and the camera convention. It is a data tool, not an experiment, so it has no plan.

- **Data:** `data/mvhumannet/48cam/MVHumanNet_Part_01/extracted/<subject>`, downloaded with [src/download_mvhumannet.py](../../../../src/download_mvhumannet.py)
- **Training code uses its own loader:** [src/option1/mvhumannet_dataset.py](../../../../src/option1/mvhumannet_dataset.py)
