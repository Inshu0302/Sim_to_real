"""
NSAI Segmentor — Full Neuro-Symbolic Pipeline

Extends the DefaultSegmentorV2 pattern to incorporate both:
  1. Category-level Geometry Embedding (CGE) from He et al. ICCV 2025
  2. Logic Tensor Network (LTN) neuro-symbolic rules from Gigante 2025 / Badreddine 2022

The total loss is:
    L = L_seg  +  λ₁ · L_GPL  +  λ₂ · L_LTN

where:
    L_seg  = CrossEntropy + Lovász  (standard semantic segmentation)
    L_GPL  = Geometry Prototype Learning from CGE
    L_LTN  = 1 - SatAgg(rules)  from the differentiable FOL rule set

Author: NSAI project
"""

import logging

import numpy as np
import torch
import torch.nn as nn

from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point
from .builder import MODELS, build_model
from .cge_loss import CategoryGeometryEmbedding
from .ltn_loss import LTNLoss


@MODELS.register_module("NSAISegmentorV2")
class NSAISegmentorV2(nn.Module):
    """Segmentor with CGE + LTN neuro-symbolic reasoning.

    Identical to CGESegmentorV2 *except*:
    - Also instantiates an ``LTNLoss`` module.
    - In ``forward()``: computes LTN loss from logits + coords and adds
      it (weighted by ``ltn_loss_weight``) to the combined loss.

    Config example::

        model = dict(
            type="NSAISegmentorV2",
            num_classes=13,
            backbone_out_channels=64,
            backbone=dict(type="PT-v3m1", ...),
            criteria=[
                dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
                dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
            ],
            # CGE
            gpl_loss_weight=0.1,
            cge=dict(sigma=0.05, sinkhorn_iters=3, momentum=0.9999),
            # LTN
            ltn_loss_weight=0.1,
            ltn=dict(phase=1, k=20, p=2.0, kappa=10.0),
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
        ltn_loss_weight: float = 0.1,
        ltn: dict = None,
        bim_points_path: str = None,
        warmstart_step: int = 100,
        ltn_warmup_step: int = 200,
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

        # --- BIM warm-start (ported from CGESegmentorV2) ---
        self.bim_points_path = bim_points_path
        self.warmstart_step = warmstart_step
        self.register_buffer("_warmstarted", torch.tensor(False))
        self.register_buffer("_train_steps", torch.tensor(0, dtype=torch.long))

        # --- LTN module ---
        ltn_cfg = ltn if ltn is not None else {}
        self.ltn_loss_weight = ltn_loss_weight
        self.ltn_warmup_step = ltn_warmup_step  # delay LTN loss activation
        self.ltn = LTNLoss(**ltn_cfg)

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
            coords = input_dict["coord"]  # [N, 3]

            # Standard segmentation loss (CE + Lovász)
            loss_seg = self.criteria(seg_logits, target)
            # GPL loss from CGE (Eq. 6)
            # OLD: always computed CGE, even for LTN-only runs where
            # gpl_loss_weight == 0.0.
            # loss_gpl = self.cge(feat, target)
            if self.gpl_loss_weight > 0:
                loss_gpl = self.cge(feat, target)
            else:
                loss_gpl = feat.sum() * 0.0

            # LTN loss — only after warm-up to let backbone stabilise
            if self._train_steps.item() >= self.ltn_warmup_step:
                loss_ltn = self.ltn(
                    seg_logits, coords,
                    offset=input_dict.get("offset", None),
                )
            else:
                loss_ltn = seg_logits.sum() * 0.0  # zero with grad

            # Combined loss
            loss = (
                loss_seg
                + self.gpl_loss_weight * loss_gpl
                + self.ltn_loss_weight * loss_ltn
            )
            return_dict["loss"] = loss
            return_dict["loss_seg"] = loss_seg.detach()
            return_dict["loss_cge"] = loss_gpl.detach()
            return_dict["loss_ltn"] = loss_ltn.detach()
            return_dict["loss_cge_weighted"] = (
                self.gpl_loss_weight * loss_gpl
            ).detach()
            return_dict["loss_ltn_weighted"] = (
                self.ltn_loss_weight * loss_ltn
            ).detach()

            # --- Momentum prototype update (Eq. 7) ---
            # OLD: updated CGE prototypes even when CGE/GPL was disabled.
            # with torch.no_grad():
            #     pred = seg_logits.argmax(dim=-1)  # [N]
            #     self.cge.update_prototypes(feat.detach(), target, pred)
            if self.gpl_loss_weight > 0:
                with torch.no_grad():
                    pred = seg_logits.argmax(dim=-1)  # [N]
                    self.cge.update_prototypes(feat.detach(), target, pred)

        elif "segment" in input_dict.keys():
            # Eval — only seg + GPL loss for logging; skip expensive LTN
            target = input_dict["segment"]
            loss_seg = self.criteria(seg_logits, target)
            # OLD: always computed CGE eval loss, even when disabled.
            # loss_gpl = self.cge(feat, target)
            if self.gpl_loss_weight > 0:
                loss_gpl = self.cge(feat, target)
            else:
                loss_gpl = feat.sum() * 0.0
            loss = loss_seg + self.gpl_loss_weight * loss_gpl
            return_dict["loss"] = loss
            return_dict["loss_seg"] = loss_seg.detach()
            return_dict["loss_cge"] = loss_gpl.detach()
            return_dict["loss_cge_weighted"] = (
                self.gpl_loss_weight * loss_gpl
            ).detach()
            return_dict["seg_logits"] = seg_logits
        else:
            # Test — no loss, just logits
            return_dict["seg_logits"] = seg_logits

        return return_dict

    # -----------------------------------------------------------------
    # BIM warm-start helpers  (ported from CGESegmentorV2)
    # -----------------------------------------------------------------

    def _build_bim_input(self, coord, labels, point_max=8000,
                          sphere_radius=6.0):
        """Build a backbone-compatible input dict from raw BIM XYZ coords."""
        device = coord.device
        grid_size = 0.02

        # SphereCrop
        center_idx = torch.randint(coord.shape[0], (1,), device=device)
        center = coord[center_idx]
        dist = torch.norm(coord - center, dim=1)
        mask = dist < sphere_radius
        if mask.sum() >= 100:
            coord = coord[mask]
            labels = labels[mask]

        if coord.shape[0] > point_max:
            idx = torch.randperm(coord.shape[0], device=device)[:point_max]
            coord = coord[idx]
            labels = labels[idx]

        coord = coord - coord.mean(dim=0, keepdim=True)
        grid_coord = torch.div(
            coord - coord.min(0)[0], grid_size, rounding_mode="trunc"
        ).int()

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
            feat=coord.clone(),
            batch=torch.zeros(N, dtype=torch.long, device=device),
            offset=torch.tensor([N], dtype=torch.long, device=device),
        )
        return input_dict, vox_labels

    @torch.no_grad()
    def _do_bim_warmstart(self):
        """Run BIM points through backbone and warm-start geometry dict A."""
        logger = logging.getLogger(__name__)
        logger.info(
            "[CGE] BIM warm-start triggered at step %d — loading %s",
            self._train_steps.item(),
            self.bim_points_path,
        )

        device = next(self.parameters()).device
        bim_data = torch.load(self.bim_points_path, map_location="cpu")

        if not bim_data:
            logger.warning("[CGE] BIM points file is empty — skipping warm-start")
            self._warmstarted.fill_(True)
            return

        was_training = self.backbone.training
        self.backbone.eval()

        class_features = {}
        for class_id, coords in sorted(bim_data.items()):
            coords_dev = coords.to(device)
            labels = torch.full(
                (coords_dev.shape[0],), class_id, dtype=torch.long,
                device=device,
            )
            input_dict, vox_labels = self._build_bim_input(coords_dev, labels)
            n_vox = vox_labels.shape[0]
            logger.info(
                "[CGE]   class %2d: %d raw → %d voxelized",
                class_id, coords.shape[0], n_vox,
            )

            with torch.cuda.amp.autocast(enabled=False):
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
                feat = point.feat
            else:
                feat = point

            class_features[class_id] = feat.detach()

        if was_training:
            self.backbone.train()

        n = self.cge.warmstart_from_features(class_features)
        self._warmstarted.fill_(True)
        logger.info(
            "[CGE] BIM warm-start complete: %d / %d classes updated",
            n, len(bim_data),
        )
