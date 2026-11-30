"""
CGE-augmented Segmentor

Extends the DefaultSegmentorV2 pattern to incorporate Category-level
Geometry Embedding (CGE) from:
    He et al., "Domain-aware Category-level Geometry Learning for
    3D Point Cloud Segmentation", ICCV 2025.

The standard segmentor's Criteria interface only sees (seg_logits, target),
which makes it impossible to thread backbone features through for the CGE
loss.  This custom segmentor solves that by computing CGE loss internally
and combining it with the standard segmentation loss:

    total_loss = loss_seg  +  λ_gpl · loss_gpl

Author: CGE adaptation for Helios / Pointcept
"""

import logging

import numpy as np
import torch
import torch.nn as nn

from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point
from .builder import MODELS, build_model
from .cge_loss import CategoryGeometryEmbedding


@MODELS.register_module("CGESegmentorV2")
class CGESegmentorV2(nn.Module):
    """Segmentor with Category-level Geometry Embedding.

    Identical to DefaultSegmentorV2 *except*:
    - Instantiates a ``CategoryGeometryEmbedding`` module.
    - In ``forward()``: computes GPL loss from backbone features and adds
      it (weighted by ``gpl_loss_weight``) to the standard seg loss.
    - After the forward pass, calls ``cge.update_prototypes()`` with
      true-positive filtering (Eq. 7).

    Config example (drop-in replacement for DefaultSegmentorV2)::

        model = dict(
            type="CGESegmentorV2",
            num_classes=13,
            backbone_out_channels=64,
            backbone=dict(type="PT-v3m1", ...),
            criteria=[
                dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
                dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
            ],
            # --- CGE-specific ---
            gpl_loss_weight=0.1,
            cge=dict(
                sigma=0.05,
                sinkhorn_iters=3,
                momentum=0.9999,
            ),
            # --- Option A: BIM warm-start (optional) ---
            bim_points_path="data/helios/bim_points.pt",  # None to disable
            warmstart_step=5000,  # ~6-7 epochs
        )
    """

    def __init__(
        self,
        num_classes: int,
        backbone_out_channels: int,
        backbone=None,
        criteria=None,
        freeze_backbone: bool = False,
        gpl_loss_weight: float = 0.1,
        cge: dict = None,
        bim_points_path: str = None,
        warmstart_step: int = 5000,
    ):
        super().__init__()

        # --- Standard segmentor components (same as DefaultSegmentorV2) ---
        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # --- CGE module ---
        cge_cfg = cge if cge is not None else {}
        self.gpl_loss_weight = gpl_loss_weight
        self.cge = CategoryGeometryEmbedding(
            feat_dim=backbone_out_channels,
            num_classes=num_classes,
            geom_dim=cge_cfg.get("geom_dim", backbone_out_channels),
            sigma=cge_cfg.get("sigma", 0.05),
            sinkhorn_iters=cge_cfg.get("sinkhorn_iters", 3),
            momentum=cge_cfg.get("momentum", 0.9999),
            stable_sinkhorn=cge_cfg.get("stable_sinkhorn", False),
            ignore_index=-1,  # Helios convention
        )

        # --- BIM warm-start (Option A) ---
        self.bim_points_path = bim_points_path
        self.warmstart_step = warmstart_step
        self.register_buffer("_warmstarted", torch.tensor(False))
        self.register_buffer("_train_steps", torch.tensor(0, dtype=torch.long))

    def forward(self, input_dict, return_point=False):
        # ---- Backbone feature extraction (identical to DefaultSegmentorV2) ----
        point = Point(input_dict)
        point = self.backbone(point)

        if isinstance(point, Point):
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat(
                    [parent.feat, point.feat[inverse]], dim=-1
                )
                point = parent
            feat = point.feat  # [N, D=backbone_out_channels]
        else:
            feat = point

        # ---- Segmentation head ----
        seg_logits = self.seg_head(feat)  # [N, C]

        return_dict = dict()
        if return_point:
            return_dict["point"] = point

        # ---- Loss computation ----
        if self.training:
            # --- BIM warm-start check (fires exactly once) ---
            self._train_steps += 1
            if (
                self.bim_points_path is not None
                and not self._warmstarted
                and self._train_steps.item() == self.warmstart_step
            ):
                self._do_bim_warmstart()

            target = input_dict["segment"]
            # Standard segmentation loss (CE + Lovasz)
            loss_seg = self.criteria(seg_logits, target)
            # GPL loss from CGE  (Eq. 6)
            loss_gpl = self.cge(feat, target)
            # Combined loss
            loss = loss_seg + self.gpl_loss_weight * loss_gpl
            return_dict["loss"] = loss

            # --- Momentum prototype update (Eq. 7) ---
            # Must be outside autograd graph
            with torch.no_grad():
                pred = seg_logits.argmax(dim=-1)  # [N]
                self.cge.update_prototypes(feat.detach(), target, pred)

        elif "segment" in input_dict.keys():
            # Eval — compute loss for logging but no prototype update
            target = input_dict["segment"]
            loss_seg = self.criteria(seg_logits, target)
            loss_gpl = self.cge(feat, target)
            loss = loss_seg + self.gpl_loss_weight * loss_gpl
            return_dict["loss"] = loss
            return_dict["seg_logits"] = seg_logits
        else:
            # Test — no loss, just logits
            return_dict["seg_logits"] = seg_logits

        return return_dict

    # -----------------------------------------------------------------
    # BIM warm-start helpers  (Option A)
    # -----------------------------------------------------------------

    def _build_bim_input(self, coord, labels, point_max=8000,
                          sphere_radius=6.0):
        """Build a backbone-compatible input dict from raw BIM XYZ coords.

        Applies SphereCrop + random subsampling, center-shift, and grid
        voxelization (same as data pipeline), then deduplicates to one
        point per voxel.

        BIM OBJs span entire floors (~50 m).  A random subsample alone
        does NOT reduce spatial extent — 10 K randomly picked points
        still span the full 50 m, creating grid_coords with ~2 500 cells
        per axis.  SpConv cannot handle such huge sparse shapes.

        The fix mirrors what the training pipeline does: **SphereCrop**.
        We pick a random seed point and keep only neighbours within
        ``sphere_radius`` (default 6 m ⇒ ≤ 12 m diameter ⇒ ≤ 600 grid
        cells at 0.02 m — well within SpConv limits).  Then we cap at
        ``point_max`` for extra safety.

        Args:
            coord:  [N, 3] float tensor.
            labels: [N] long tensor — class IDs per point.
            point_max: Maximum number of points to keep after crop.
            sphere_radius: Crop radius in metres (default 6.0).

        Returns:
            (input_dict, vox_labels) where vox_labels are the class IDs
            after voxel dedup (aligned with backbone output features).
        """
        device = coord.device
        grid_size = 0.02  # same as training config

        # ---- SphereCrop: limit spatial extent ----
        # Pick a random point as centre, keep everything within radius.
        center_idx = torch.randint(coord.shape[0], (1,), device=device)
        center = coord[center_idx]
        dist = torch.norm(coord - center, dim=1)
        mask = dist < sphere_radius
        if mask.sum() >= 100:          # keep crop only if enough points
            coord = coord[mask]
            labels = labels[mask]

        # ---- Random subsample (secondary cap) ----
        if coord.shape[0] > point_max:
            idx = torch.randperm(coord.shape[0], device=device)[:point_max]
            coord = coord[idx]
            labels = labels[idx]

        # Center shift (like CenterShift in the pipeline)
        coord = coord - coord.mean(dim=0, keepdim=True)

        # Grid coordinates
        grid_coord = torch.div(
            coord - coord.min(0)[0], grid_size, rounding_mode="trunc"
        ).int()

        # Voxel dedup: keep one point per grid cell (mimics GridSample)
        gc = grid_coord.long()
        offsets = gc.max(dim=0)[0] + 1
        grid_hash = (
            gc[:, 0] * (offsets[1] * offsets[2])
            + gc[:, 1] * offsets[2]
            + gc[:, 2]
        )
        _, unique_idx = np.unique(grid_hash.cpu().numpy(), return_index=True)
        unique_idx = torch.from_numpy(unique_idx.copy()).to(device)

        coord = coord[unique_idx]
        grid_coord = grid_coord[unique_idx]
        vox_labels = labels[unique_idx]
        N = coord.shape[0]

        input_dict = dict(
            coord=coord,
            grid_coord=grid_coord,
            grid_size=grid_size,
            feat=coord.clone(),  # XYZ-only features (feat_keys=("coord",))
            batch=torch.zeros(N, dtype=torch.long, device=device),
            offset=torch.tensor([N], dtype=torch.long, device=device),
        )
        return input_dict, vox_labels

    @torch.no_grad()
    def _do_bim_warmstart(self):
        """Run BIM points through the backbone and warm-start A.

        Loads pre-extracted BIM surface points, passes them through the
        (partially-trained) backbone **one class at a time** to avoid
        SpConv algorithm failures with huge sparse tensors (training
        batches are capped at ~120K points by SphereCrop, but the full
        BIM set is 400K+).
        """
        logger = logging.getLogger(__name__)
        logger.info(
            "[CGE] BIM warm-start triggered at step %d — loading %s",
            self._train_steps.item(),
            self.bim_points_path,
        )

        device = next(self.parameters()).device
        bim_data = torch.load(self.bim_points_path, map_location="cpu")

        if not bim_data:
            logger.warning(
                "[CGE] BIM points file is empty — skipping warm-start"
            )
            self._warmstarted.fill_(True)
            return

        # Switch backbone to eval (disable dropout, freeze BN stats)
        was_training = self.backbone.training
        self.backbone.eval()

        # Process each class independently through the backbone
        class_features = {}
        for class_id, coords in sorted(bim_data.items()):
            coords_dev = coords.to(device)
            labels = torch.full(
                (coords_dev.shape[0],), class_id, dtype=torch.long,
                device=device,
            )

            # Build backbone-compatible input (voxelize single class)
            input_dict, vox_labels = self._build_bim_input(coords_dev, labels)
            n_vox = vox_labels.shape[0]
            logger.info(
                "[CGE]   class %2d: %d raw → %d voxelized",
                class_id, coords.shape[0], n_vox,
            )

            # Forward through backbone (disable AMP — SpConv's
            # implicit_gemm algorithm selector can fail on fp16 with
            # unusual point-cloud shapes)
            with torch.cuda.amp.autocast(enabled=False):
                point = Point(input_dict)
                point = self.backbone(point)

            # Unwind pooling hierarchy (identical to forward())
            if isinstance(point, Point):
                while "pooling_parent" in point.keys():
                    assert "pooling_inverse" in point.keys()
                    parent = point.pop("pooling_parent")
                    inverse = point.pop("pooling_inverse")
                    parent.feat = torch.cat(
                        [parent.feat, point.feat[inverse]], dim=-1
                    )
                    point = parent
                feat = point.feat
            else:
                feat = point

            class_features[class_id] = feat.detach()

        # Restore backbone mode
        if was_training:
            self.backbone.train()

        # Warm-start the geometry dictionary A
        n = self.cge.warmstart_from_features(class_features)
        self._warmstarted.fill_(True)
        logger.info(
            "[CGE] BIM warm-start complete: %d / %d classes updated",
            n,
            len(bim_data),
        )
