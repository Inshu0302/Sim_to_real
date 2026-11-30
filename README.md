# Domain generalisation via Neuro-symbolic AI for complex construction scene point cloud segmentation

**Inshu Chauhan, Mohammad Hassan Vali, Olli Seppänen** — Aalto University

*ISPRS Journal of Photogrammetry and Remote Sensing* (under review)

This repository contains the code of the Category-level Geometry Embedding (CGE) and Logic Tensor Network (LTN) branches used in the paper.

## Pipeline

![Pipeline overview](assets/pipeline.png)

Labelled synthetic point clouds are generated from multi-trade IFC models by physics-based virtual laser scanning (HELIOS++). A Point Transformer V3 backbone is trained on these data with three layered domain-generalisation strategies (physics-motivated augmentation, CGE and LTN) and evaluated on unseen real TLS scans.

## Code

The backbone is Point Transformer V3 from the public [Pointcept](https://github.com/Pointcept/Pointcept) codebase. This repository adds two auxiliary branches on top of it:

| Module | File | What it does |
|---|---|---|
| Category-level Geometry Embedding (CGE) | `pointcept_ext/models/cge_loss.py` | Per-class geometry prototypes matched to backbone features with Sinkhorn optimal transport; geometry prototype loss $\mathcal{L}_{\text{GPL}}$. Adapted from He et al. (ICCV 2025); only the CGE branch is implemented. |
| Logic Tensor Network (LTN) rules | `pointcept_ext/models/ltn_loss.py` | k-NN/PCA geometric predicates (Type 1 point, Type 2 pair, Type 3 cross-section), 35 first-order rules, and the satisfaction loss $\mathcal{L}_{\text{LTN}} = 1 - \text{SatAgg}$. |
| Segmentor with both branches | `pointcept_ext/models/ltn_segmentor.py` | `NSAISegmentorV2`: $\mathcal{L} = \mathcal{L}_{\text{seg}} + \lambda_{\text{GPL}}\mathcal{L}_{\text{GPL}} + \lambda_{\text{LTN}}\mathcal{L}_{\text{LTN}}$. Used for all CGE and LTN configurations in the paper. |
| Segmentor with CGE only | `pointcept_ext/models/cge_segmentor.py` | `CGESegmentorV2`; kept for completeness, not used in the reported runs. |

The four model files are byte-identical to the files used for the reported training runs (`pointcept_ext/models/SHA256SUMS`).

## Configurations

`configs/helios/` holds the full training configuration of each configuration in the paper, as saved by Pointcept at training time (only `save_path` was replaced).

| Config | Paper | Branches | Seeds in the paper |
|---|---|---|---|
| `semseg-ptv3-helios-A0.py` | A0 | PTv3, tuned hyperparameters, no augmentation | 1, 2, 3 |
| `semseg-ptv3-helios-A1.py` | A1 | A0 + physics-motivated augmentation | 31, 32, 33 |
| `semseg-ptv3-helios-A2-BIM.py` | A2-BIM | A1 + CGE, BIM-initialised prototypes | 31, 32, 33 |
| `semseg-ptv3-helios-A2-dynamic.py` | A2-dynamic | A1 + CGE, dynamically initialised prototypes | 31, 32, 33 |
| `semseg-ptv3-helios-A4.py` | A4 | A1 + LTN | 31, 32, 33 |
| `semseg-ptv3-helios-A3-BIM.py` | A3-BIM | A1 + CGE (BIM) + LTN | 31, 32, 33 |
| `semseg-ptv3-helios-A3-dynamic.py` | A3-dynamic | A1 + CGE (dynamic) + LTN | 31, 32, 33 |

The config files carry the first seed; set `seed` for the other runs. The ablations switch a branch off through its loss weight (`gpl_loss_weight` or `ltn_loss_weight` = 0). The BIM-initialised variants set `bim_points_path`; the dynamic variants leave it unset.

## Installation

1. Install Pointcept and its dependencies following the [Pointcept instructions](https://github.com/Pointcept/Pointcept#installation).
2. Copy the modules and configs into the checkout:

   ```bash
   bash scripts/install_into_pointcept.sh /path/to/Pointcept
   ```

   This copies the four model files to `pointcept/models/`, registers `CGESegmentorV2` and `NSAISegmentorV2` in `pointcept/models/__init__.py`, and copies the configs to `configs/helios/`.

## Data

Pointcept `DefaultDataset` layout under `data/helios/`:

```
data/helios/
├── train/<scene>/coord.npy, segment.npy    # synthetic Floors 1, 3, 5, 7 (32 scenes)
├── val/<scene>/coord.npy, segment.npy      # synthetic Floor 2 (8 scenes)
├── test/<scene>/coord.npy                   # scans to predict (e.g. the real TLS scans)
└── bim_points.pt                           # BIM surface samples for the BIM-initialised CGE variants
```

`coord.npy` holds XYZ coordinates (float32, metres) and `segment.npy` the class index (13 classes: Beam, Cable_Tray, Ceiling, Clutter, Column, Door, Drainage_pipe, Duct, Floor, Pipe, Sprinkler, Wall, Window). `bim_points.pt` is a dict `{class_id: Tensor[N_c, 3]}` of points sampled from the IFC-derived meshes; `scripts/extract_bim_points.py` creates it.

## Training

From the Pointcept root, for example:

```bash
sh scripts/train.sh -g 1 -d helios -c semseg-ptv3-helios-A3-dynamic -n A3-dynamic-s31
```

## Acknowledgements

PTv3 and the training framework are from [Pointcept](https://github.com/Pointcept/Pointcept). The CGE branch follows He et al., *Domain-aware Category-level Geometry Learning for 3D Point Cloud Segmentation*, ICCV 2025. The LTN formulation follows Badreddine et al. (2022), *Logic Tensor Networks*, Artificial Intelligence 303.

## License

This code is released under the [MIT License](LICENSE). Pointcept and PTv3 are subject to their own licence.

## Citation

If you use this code, please cite:

```bibtex
@article{chauhan2026domain,
  title   = {Domain generalisation via Neuro-symbolic {AI} for complex construction scene point cloud segmentation},
  author  = {Chauhan, Inshu and Vali, Mohammad Hassan and Sepp{\"a}nen, Olli},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  year    = {2026},
  note    = {Under review}
}
```
