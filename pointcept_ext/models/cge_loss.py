"""
Category-level Geometry Embedding (CGE) Module

Implements the CGE component from:
    He et al., "Domain-aware Category-level Geometry Learning for
    3D Point Cloud Segmentation", ICCV 2025.

Only the CGE branch (Eqs. 2-7) is implemented. The weather-specific GCL
branch (Eqs. 8-9) is deliberately omitted — its augmentations target
LiDAR adverse-weather domain gaps and are irrelevant for the
indoor BIM-to-construction-scan setting of Helios.

Author: CGE adaptation for Helios / Pointcept
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models.layers import trunc_normal_ as _timm_trunc_normal_
except Exception:
    _timm_trunc_normal_ = None


def _init_trunc_normal_(tensor: torch.Tensor, mean: float = 0.0,
                        std: float = 0.02) -> torch.Tensor:
    """Initialise tensor with the CGE paper's truncated normal convention."""
    if _timm_trunc_normal_ is not None:
        return _timm_trunc_normal_(tensor, mean=mean, std=std)
    return nn.init.trunc_normal_(
        tensor,
        mean=mean,
        std=std,
        a=mean - 2 * std,
        b=mean + 2 * std,
    )


# ---------------------------------------------------------------------------
# Sinkhorn-Knopp Optimal Transport  (Eq. 2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def sinkhorn_knopp(
    cost: torch.Tensor,
    sigma: float = 0.05,
    num_iters: int = 3,
) -> torch.Tensor:
    """Solve the entropy-regularised OT problem via Sinkhorn-Knopp iterations.

    Given a cost matrix  C ∈ R^{N_c × M},  return the optimal transport plan
        W* = diag(u) · exp(-C / σ) · diag(v)
    where u, v are found by alternating row/column normalisation.

    Args:
        cost:      Pairwise cost matrix  [N_c, M].
        sigma:     Entropic regularisation (paper default 0.05).
        num_iters: Number of Sinkhorn iterations (paper uses 3).

    Returns:
        W*  [N_c, M]  —  optimal transport plan (soft assignment).
    """
    # Kernel  K = exp(-C / σ)
    K = torch.exp(-cost / sigma)  # [N_c, M]

    # Uniform marginals — both sides sum to 1
    N_c, M = K.shape
    # Row & column scaling vectors (initialised to uniform)
    u = torch.ones(N_c, 1, device=K.device, dtype=K.dtype) / N_c
    v = torch.ones(1, M, device=K.device, dtype=K.dtype) / M

    for _ in range(num_iters):
        # Row normalisation: u_i = r_i / (K v)_i   with uniform marginal r
        u = (1.0 / N_c) / (K @ v.T + 1e-8)  # [N_c, 1]
        # Column normalisation: v_j = c_j / (K^T u)_j  with uniform marginal c
        v = (1.0 / M) / (K.T @ u + 1e-8).T  # [1, M]

    # W* = diag(u) K diag(v)
    W_star = u * K * v  # broadcasting: [N_c, 1] * [N_c, M] * [1, M]
    return W_star


# ---------------------------------------------------------------------------
# CategoryGeometryEmbedding  (Eqs. 3-7)
# ---------------------------------------------------------------------------


class CategoryGeometryEmbedding(nn.Module):
    """Category-level Geometry Embedding (CGE).

    Maintains a *geometry dictionary*  A ∈ R^{D × C × M}  that maps backbone
    features into per-class geometry space, and a learnable *correlation
    matrix*  Q ∈ R^{CM × C}  that projects geometry embeddings to class
    probabilities for the GPL loss.

    Lifecycle within a training step
    ─────────────────────────────────
    1. ``forward(feat, target)``
       • Computes A_batch from the current batch  (Eqs. 2-4)
       • Embeds all points  G = F A              (Eq. 5)
       • Returns GPL loss                         (Eq. 6)
    2. ``update_prototypes(feat, target, pred)``   (Eq. 7)
       • Momentum-updates the persistent A buffer using only true-positive
         points  (called under torch.no_grad by the segmentor).

    Args:
        feat_dim:       D — backbone output channels  (64 for Helios).
        num_classes:    C — number of semantic classes  (13 for Helios).
        geom_dim:       M — geometry property dimension (default = D).
        sigma:          Entropic regularisation for Sinkhorn OT.
        sinkhorn_iters: Number of Sinkhorn iterations.
        momentum:       ε for EMA update of A  (paper: 0.9999).
        ignore_index:   Label value to ignore (-1 for Helios).
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        geom_dim: int = None,
        sigma: float = 0.05,
        sinkhorn_iters: int = 3,
        momentum: float = 0.9999,
        stable_sinkhorn: bool = False,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.feat_dim = feat_dim  # D
        self.num_classes = num_classes  # C
        self.geom_dim = geom_dim if geom_dim is not None else feat_dim  # M
        self.sigma = sigma
        self.sinkhorn_iters = sinkhorn_iters
        self.momentum = momentum
        # Opt-in while legacy campaigns are still running/requeueable.  New
        # campaigns set this to True so all OT/prototype math is performed in
        # float32 outside AMP.  The legacy False path is retained only for
        # exact reproducibility of already-started experiments.
        self.stable_sinkhorn = stable_sinkhorn
        self.ignore_index = ignore_index

        # Persistent geometry dictionary  A ∈ R^{D × C × M}   (Eq. 7 buffer)
        # OLD, degenerate bootstrap:
        # Initialised to zeros: first Sinkhorn gives uniform W*, so A becomes
        # the class-mean feature direction — a clean bootstrap consistent with
        # the paper's iterative refinement (Eqs. 2-4 → Eq. 7).
        # self.register_buffer(
        #     "A", torch.zeros(self.feat_dim, self.num_classes, self.geom_dim)
        # )
        #
        # OLD local mathfix: random unit-norm attribute columns.
        # A_init = torch.randn(self.feat_dim, self.num_classes, self.geom_dim)
        # A_init = F.normalize(A_init, dim=0)
        #
        # Paper/authors: truncated normal with mean=0 and std=0.02, using
        # timm.models.layers.trunc_normal_ in the original implementation.
        A_init = torch.empty(self.feat_dim, self.num_classes, self.geom_dim)
        _init_trunc_normal_(A_init, mean=0.0, std=0.02)
        self.register_buffer("A", A_init)
        # Track whether A has been initialised from real data
        self.register_buffer("_initialised", torch.tensor(False))
        self.register_buffer(
            "_class_initialised",
            torch.zeros(self.num_classes, dtype=torch.bool),
        )

        # Learnable correlation matrix  Q ∈ R^{C*M × C}   (Eq. 6)
        self.Q = nn.Linear(self.num_classes * self.geom_dim, self.num_classes, bias=False)

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _class_mask(self, target: torch.Tensor, c: int) -> torch.Tensor:
        """Boolean mask for points belonging to class *c* (ignoring ignore_index)."""
        return target == c

    def _compute_cost_matrix(self, feat_c: torch.Tensor, c: int) -> torch.Tensor:
        """Compute cost matrix for Sinkhorn OT  (paper Eq. 2).

        The paper defines the initial geometry scores as:
            G^0_{(c,N_c)} = F_{(c,N_c)} · A_c
        where A_c ∈ R^{D×M} is the current geometry dictionary slice
        for class c.

        OLD interpretation:
            cost = F.normalize(feat_c) @ A_c
        This feeds a similarity directly into exp(-cost / sigma), so high
        similarity receives less transport mass.

        Current interpretation:
            cost = 1 - cosine_similarity(F, A_c)
        This keeps the Sinkhorn input distance-like and non-negative.

        Features are L2-normalised before the projection so that dot-
        product entries stay bounded, keeping exp(-cost/σ) well-
        conditioned with σ = 0.05.

        Args:
            feat_c: [N_c, D] — backbone features for class c points.
            c:      Class index (selects self.A[:, c, :]).

        Returns:
            cost  [N_c, M] — non-negative distance-like Sinkhorn cost.
        """
        feat_norm = F.normalize(feat_c, dim=-1)   # [N_c, D]
        # OLD, similarity-as-cost path:
        # A_c = self.A[:, c, :]                    # [D, M]
        # cost = feat_norm @ A_c                   # [N_c, M]
        A_c = F.normalize(self.A[:, c, :], dim=0)  # [D, M]
        similarity = feat_norm @ A_c               # [N_c, M]
        cost = 1.0 - similarity.clamp(-1.0, 1.0)   # [N_c, M]
        return cost

    def _compute_class_prototypes(
        self,
        feat_c: torch.Tensor,
        c: int,
    ) -> torch.Tensor:
        """Build one class dictionary slice, optionally using stable FP32 OT.

        CUDA AMP float16 is unsafe for the Sinkhorn kernel at sigma=0.05:
        exp(-cost / sigma) and the 1e-8 denominator guard can underflow,
        yielding non-finite transport weights.  The corrected path disables
        autocast for the complete cost -> transport -> prototype operation.
        """
        if self.stable_sinkhorn:
            with torch.autocast(device_type=feat_c.device.type, enabled=False):
                feat_work = feat_c.float()
                cost = self._compute_cost_matrix(feat_work, c).float()
                W_star = sinkhorn_knopp(
                    cost, sigma=self.sigma, num_iters=self.sinkhorn_iters
                )
                A_c = F.normalize(feat_work.T @ W_star, dim=0)
            if not torch.isfinite(A_c).all():
                raise FloatingPointError(
                    f"Non-finite stable CGE prototype for class {c}"
                )
            return A_c.to(dtype=self.A.dtype)

        # Legacy AMP-sensitive path retained for reproducibility.
        cost = self._compute_cost_matrix(feat_c, c)
        W_star = sinkhorn_knopp(
            cost, sigma=self.sigma, num_iters=self.sinkhorn_iters
        )
        return F.normalize(feat_c.T @ W_star, dim=0)

    # -----------------------------------------------------------------
    # Forward  (Eqs. 5-6)
    # -----------------------------------------------------------------

    def forward(self, feat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the GPL loss  L_GPL  (Eq. 6).

        Args:
            feat:   Backbone features  [N, D].
            target: Ground-truth labels [N]  (values in {0..C-1, ignore_index}).

        Returns:
            Scalar GPL loss.
        """
        N = feat.shape[0]
        C, M = self.num_classes, self.geom_dim

        # --- Use the persistent (momentum-smoothed) geometry dictionary ---
        # Clone so that inplace updates in update_prototypes() don't
        # invalidate the autograd graph (version-check safe).
        A = self.A.clone()  # [D, C, M]

        # Eq. 5 — G = F @ A   →  [N, C, M]
        # Reshape A to [D, C*M], multiply, then reshape back
        G = feat @ A.reshape(self.feat_dim, C * M)  # [N, C*M]

        # Eq. 6 — L_GPL = CE( softmax(G @ Q), Y )
        logits = self.Q(G)  # [N, C]

        # Build valid mask (ignore ignore_index points)
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return feat.sum() * 0.0  # no valid points — return zero loss with grad

        loss = F.cross_entropy(
            logits[valid], target[valid], ignore_index=self.ignore_index
        )
        return loss

    # -----------------------------------------------------------------
    # Momentum prototype update  (Eq. 7)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def update_prototypes(
        self,
        feat: torch.Tensor,
        target: torch.Tensor,
        pred: torch.Tensor,
    ) -> None:
        """EMA-update the geometry dictionary A using true-positive points (Eq. 7).

        Args:
            feat:   Backbone features  [N, D].
            target: Ground-truth labels [N].
            pred:   Predicted class indices [N]  (argmax of seg_logits).
        """
        D, C, M = self.feat_dim, self.num_classes, self.geom_dim
        prototype_dtype = self.A.dtype if self.stable_sinkhorn else feat.dtype
        A_new = torch.zeros(
            D, C, M, device=feat.device, dtype=prototype_dtype
        )
        any_updated = False

        for c in range(C):
            # True-positive mask: both label AND prediction agree on class c
            tp_mask = (target == c) & (pred == c)
            if tp_mask.sum() < 2:
                continue
            feat_c = feat[tp_mask]  # [N_tp, D]

            # Sinkhorn OT followed by L2-normalisation (Eq. 7).
            A_c = self._compute_class_prototypes(feat_c, c)
            A_new[:, c, :] = A_c
            any_updated = True

        if not any_updated:
            return

        # OLD: global initialisation flag.  Once any class was initialised,
        # later first-time classes were blended with high-momentum random/zero A.
        # if not self._initialised:
        #     mask = A_new.abs().sum(dim=(0, 2)) > 0
        #     self.A[:, mask, :] = A_new[:, mask, :]
        #     self._initialised.fill_(True)
        # else:
        #     mask = A_new.abs().sum(dim=(0, 2)) > 0
        #     eps = self.momentum
        #     self.A[:, mask, :] = (
        #         eps * self.A[:, mask, :] + (1 - eps) * A_new[:, mask, :]
        #     )
        #
        # Per-class initialisation: first real update overwrites that class;
        # subsequent updates use the paper-style EMA.
        mask = A_new.abs().sum(dim=(0, 2)) > 0  # [C]
        cold_mask = mask & ~self._class_initialised
        warm_mask = mask & self._class_initialised

        if cold_mask.any():
            self.A[:, cold_mask, :] = A_new[:, cold_mask, :]
            self._class_initialised[cold_mask] = True

        if warm_mask.any():
            eps = self.momentum
            self.A[:, warm_mask, :] = (
                eps * self.A[:, warm_mask, :] + (1 - eps) * A_new[:, warm_mask, :]
            )
            self.A[:, warm_mask, :] = F.normalize(self.A[:, warm_mask, :], dim=0)

        self._initialised.fill_(bool(self._class_initialised.any()))

    # -----------------------------------------------------------------
    # BIM warm-start  (Option A)
    # -----------------------------------------------------------------

    @torch.no_grad()
    def warmstart_from_features(self, class_features: dict) -> int:
        """Overwrite geometry dictionary A with BIM-derived prototypes (Option A).

        Takes pre-computed per-class backbone features extracted from BIM
        mesh point clouds and builds A_BIM using the same Sinkhorn OT
        procedure (Eqs. 2-3).  Overwrites the current A buffer for all
        classes that have BIM features.

        Args:
            class_features: {class_id (int): features Tensor [N_c, D]}

        Returns:
            Number of class slots updated.
        """
        import logging
        logger = logging.getLogger(__name__)

        D, C, M = self.feat_dim, self.num_classes, self.geom_dim
        A_bim = torch.zeros(D, C, M, device=self.A.device, dtype=self.A.dtype)

        for c, feat_c in class_features.items():
            if c >= C or feat_c.shape[0] < 2:
                continue
            feat_c = feat_c.to(device=self.A.device, dtype=self.A.dtype)

            logger.info(
                "[CGE warmstart] class %d: feat shape=%s, "
                "norm_range=[%.4f, %.4f], has_nan=%s",
                c, list(feat_c.shape),
                feat_c.norm(dim=-1).min().item(),
                feat_c.norm(dim=-1).max().item(),
                bool(feat_c.isnan().any()),
            )

            # Eqs. 2-3: Sinkhorn OT using the same distance-like cost as
            # update_prototypes(): 1 - cosine_similarity(F_c, A_c).
            A_c = self._compute_class_prototypes(feat_c, c)

            # NaN safety net (should not trigger with correct cost formula)
            if A_c.isnan().any() and not self.stable_sinkhorn:
                logger.warning(
                    "[CGE warmstart] class %d: NaN in A_c — "
                    "falling back to class-mean feature", c,
                )
                A_c = feat_c.mean(dim=0).unsqueeze(-1).expand(D, M)
                A_c = F.normalize(A_c, dim=0)

            if self.stable_sinkhorn and not torch.isfinite(A_c).all():
                raise FloatingPointError(
                    f"Non-finite BIM warm-start prototype for class {c}"
                )

            if not A_c.isnan().any():
                A_bim[:, c, :] = A_c
            else:
                logger.warning(
                    "[CGE warmstart] class %d: still NaN — skipping", c,
                )

        # Overwrite A for classes that have BIM data
        mask = A_bim.abs().sum(dim=(0, 2)) > 0  # [C]
        n_updated = mask.sum().item()
        if n_updated > 0:
            self.A[:, mask, :] = A_bim[:, mask, :]
            self._class_initialised[mask] = True
            self._initialised.fill_(True)
        return n_updated
