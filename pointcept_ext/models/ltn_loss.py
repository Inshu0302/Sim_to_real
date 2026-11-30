"""
Logic Tensor Network (LTN) Loss Module for Neuro-Symbolic Segmentation

Implements differentiable First-Order Logic rules as a regularization loss
for MEP point cloud semantic segmentation. Rules encode domain knowledge
about geometric properties of building elements (pipes are round, floors
are horizontal, etc.) using Stable Product Real Logic fuzzy semantics.

Architecture:
    coords [N,3] → k-NN PCA → geometric predicates  ─┐
    logits [N,C] → softmax → class predicates         ─┤→ rule evaluation → L_LTN
                                                        │
    Rules are evaluated per-point (Type 1), per-pair    │
    (Type 2), or per-cross-section (Type 3) and         │
    aggregated via SatAgg(pME).                        ─┘

Reference:
    - Gigante, "Integrating Neuro-Symbolic Reasoning into 3D Point Cloud
      Semantic Segmentation", PoliTO 2025
    - Badreddine et al., "Logic Tensor Networks", AIJ 2022
    - He et al., "Domain-aware CGE for 3D Point Clouds", ICCV 2025

See: NEURO_SYMBOLIC_RULES_V4.md for full rule definitions.

Author: NSAI project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════
# Section A: Stable Product Real Logic — Fuzzy Operators
# ═══════════════════════════════════════════════════════════════════════════

EPS = 1e-4  # stability epsilon (matches LTNTorch default)


def pi_0(x: torch.Tensor) -> torch.Tensor:
    """Project [0,1] → (0,1]: ensures input is never exactly 0."""
    return (1 - EPS) * x + EPS


def pi_1(x: torch.Tensor) -> torch.Tensor:
    """Project [0,1] → [0,1): ensures input is never exactly 1."""
    return (1 - EPS) * x


def stable_and(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Goguen (product) conjunction: And(a,b) = π₀(a) · π₀(b)."""
    return pi_0(a) * pi_0(b)


def stable_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Goguen (probabilistic sum) disjunction: Or(a,b) = π₁(a) + π₁(b) - π₁(a)·π₁(b)."""
    a_, b_ = pi_1(a), pi_1(b)
    return a_ + b_ - a_ * b_


def stable_implies(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reichenbach implication: Implies(a,b) = 1 - π₀(a) + π₀(a)·π₁(b)."""
    a_, b_ = pi_0(a), pi_1(b)
    return 1.0 - a_ + a_ * b_


def stable_not(a: torch.Tensor) -> torch.Tensor:
    """Standard negation: Not(a) = 1 - a."""
    return 1.0 - a


def multi_or(*args: torch.Tensor) -> torch.Tensor:
    """Chain probabilistic-sum OR over multiple arguments: Or(a, b, c, ...)."""
    result = args[0]
    for a in args[1:]:
        result = stable_or(result, a)
    return result


def p_mean_error(xs: torch.Tensor, p: float = 2.0) -> torch.Tensor:
    """pMeanError aggregation (ForAll semantics).

    A_pME(x₁,...,xₙ) = 1 - (1/n · Σ(1 - π₁(xᵢ))^p)^(1/p)

    Args:
        xs: Tensor of truth values [N] or [N, ...].
        p: Exponent (default 2.0, matching thesis).

    Returns:
        Scalar aggregated truth value.
    """
    xs = pi_1(xs)
    errors = torch.pow(1.0 - xs, p)
    return 1.0 - torch.pow(errors.mean(), 1.0 / p)


def sat_agg(*closed_formulas: torch.Tensor, p: float = 2.0) -> torch.Tensor:
    """SatAgg: aggregate satisfaction of multiple closed formulas (rules).

    Uses pMeanError over the stacked rule truth values.

    Args:
        closed_formulas: Variable number of scalar tensors in [0,1].
        p: Exponent for pME aggregation.

    Returns:
        Scalar overall satisfaction level.
    """
    stacked = torch.stack(list(closed_formulas), dim=0)
    return p_mean_error(stacked, p=p)


# ═══════════════════════════════════════════════════════════════════════════
# Section B: Geometric Predicate Computation (Types 1 & 3)
# ═══════════════════════════════════════════════════════════════════════════


def batched_knn(coords: torch.Tensor, k: int = 20) -> torch.Tensor:
    """Compute k-nearest-neighbor indices using pure PyTorch.

    Uses cdist + topk — no external dependency. For 120K points with k=20,
    this is computed in chunks to avoid OOM on the N×N distance matrix.

    Args:
        coords: [N, 3] point coordinates.
        k: Number of true neighbors (excluding self).

    Returns:
        idx: [N, k] indices of k nearest neighbors (self excluded).
    """
    N = coords.shape[0]
    device = coords.device

    # Chunk size to keep memory tractable: N×chunk distance matrix
    # 1024 keeps each cdist call ≤ ~500 MB even for 120k-point samples,
    # avoiding OOM due to CUDA memory fragmentation.
    chunk_size = min(N, 1024)
    all_idx = torch.empty(N, k, dtype=torch.long, device=device)

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        # Distance from chunk to all points: [chunk, N]
        dists = torch.cdist(coords[start:end], coords)  # [chunk, N]
        # k+1 because self is included (distance=0), then strip self
        _, idx = dists.topk(k + 1, dim=1, largest=False)  # [chunk, k+1]
        all_idx[start:end] = idx[:, 1:]  # exclude self (index 0)

    return all_idx


def compute_type1_predicates(
    coords: torch.Tensor,
    knn_idx: torch.Tensor,
    kappa: float = 10.0,
    tau_high: float = 0.7,
    tau_low: float = 0.3,
    tau_small: int = 50,
    radius_for_density: float = 0.1,
) -> dict:
    """Compute Type 1 geometric predicates from PCA on k-NN neighborhoods.

    Args:
        coords: [N, 3] point coordinates.
        knn_idx: [N, k] k-nearest-neighbor indices.
        kappa: Sigmoid temperature for soft thresholds.
        tau_high: Relative z threshold for HighZ.
        tau_low: Relative z threshold for LowZ.
        tau_small: Point-count threshold for SmallNeighborhood.
        radius_for_density: Radius for density counting.

    Returns:
        Dict with keys: verticality, horizontality, planarity, linearity,
        surface_variation, high_z, low_z, small_neighborhood.
        Also returns 'eigenvalues' [N,3] and 'eigenvectors' [N,3,3] for
        reuse by Type 3 predicates.
    """
    N, k = knn_idx.shape
    device = coords.device

    # Gather neighbor coordinates: [N, k, 3]
    neighbors = coords[knn_idx]

    # Center neighborhoods
    centroids = neighbors.mean(dim=1, keepdim=True)  # [N, 1, 3]
    centered = neighbors - centroids  # [N, k, 3]

    # Covariance matrix per neighborhood: [N, 3, 3]
    cov = centered.transpose(-1, -2) @ centered / k

    # Eigendecomposition (ascending order)
    # eigh does not support float16 — cast to float32, then back
    eigenvalues, eigenvectors = torch.linalg.eigh(cov.float())  # [N, 3], [N, 3, 3]
    eigenvalues = eigenvalues.to(cov.dtype)
    eigenvectors = eigenvectors.to(cov.dtype)

    # Flip to descending: λ₁ ≥ λ₂ ≥ λ₃
    lam = eigenvalues.flip(-1).clamp(min=1e-8)  # [N, 3]
    evecs = eigenvectors.flip(-1)  # [N, 3, 3] — columns are eigenvectors

    # Normal direction = eigenvector of smallest eigenvalue (now last column after flip)
    # But since we flipped, smallest is at index 2
    normals = evecs[:, :, 2]  # [N, 3]
    # Ensure normals point "upward" (consistent sign)
    normals = torch.where(
        normals[:, 2:3] < 0, -normals, normals
    )  # flip if z < 0

    # --- Type 1 predicates ---
    nz_sq = normals[:, 2] ** 2  # [N]

    verticality = (1.0 - nz_sq).clamp(0, 1)
    horizontality = nz_sq.clamp(0, 1)
    planarity = ((lam[:, 1] - lam[:, 2]) / lam[:, 0]).clamp(0, 1)
    linearity = ((lam[:, 0] - lam[:, 1]) / lam[:, 0]).clamp(0, 1)
    surface_variation = (lam[:, 2] / lam.sum(dim=-1)).clamp(0, 1)

    # Height predicates (relative within crop)
    z = coords[:, 2]
    z_range = z.max() - z.min() + 1e-8
    z_rel = (z - z.min()) / z_range  # [N] in [0, 1]
    high_z = torch.sigmoid(kappa * (z_rel - tau_high))
    low_z = torch.sigmoid(kappa * (tau_low - z_rel))

    # SmallNeighborhood: count points within radius (using k-NN distances as proxy)
    # Distance to k-th neighbor as density estimate
    knn_dists = torch.norm(neighbors - coords.unsqueeze(1), dim=-1)  # [N, k]
    # Count neighbors within radius_for_density
    within_radius = (knn_dists < radius_for_density).float().sum(dim=1)  # [N]
    small_neighborhood = torch.sigmoid(kappa * (tau_small - within_radius))

    return {
        "verticality": verticality,
        "horizontality": horizontality,
        "planarity": planarity,
        "linearity": linearity,
        "surface_variation": surface_variation,
        "high_z": high_z,
        "low_z": low_z,
        "small_neighborhood": small_neighborhood,
        # Reusable intermediates
        "_eigenvalues": lam,
        "_eigenvectors": evecs,
        "_normals": normals,
        "_knn_dists": knn_dists,
    }


def compute_type3_predicates(
    coords: torch.Tensor,
    knn_idx: torch.Tensor,
    eigenvectors: torch.Tensor,
    linearity: torch.Tensor,
    lin_threshold: float = 0.3,
    kappa: float = 10.0,
    tau_large_cs: float = 0.15,
    tau_small_cs: float = 0.04,
) -> dict:
    """Compute Type 3 cross-section predicates for MEP differentiation.

    Only meaningful for points with high linearity. For non-linear points,
    returns neutral value 0.5 to avoid injecting noise into rules.

    Args:
        coords: [N, 3] point coordinates.
        knn_idx: [N, k] k-NN indices (same as Type 1).
        eigenvectors: [N, 3, 3] from Type 1 PCA (descending order).
        linearity: [N] linearity predicate from Type 1.
        lin_threshold: Gate threshold — only compute for linearity > this.
        kappa: Sigmoid temperature.
        tau_large_cs: Threshold for LargeCrossSection (meters).
        tau_small_cs: Threshold for SmallCrossSection (meters).

    Returns:
        Dict with: cross_section_roundness, large_cross_section, small_cross_section.
    """
    N = coords.shape[0]
    device = coords.device

    # Default neutral values (will not push rules in either direction)
    roundness = torch.full((N,), 0.5, device=device)
    large_cs = torch.full((N,), 0.5, device=device)
    small_cs = torch.full((N,), 0.5, device=device)

    # Mask: only compute for sufficiently linear points
    lin_mask = linearity > lin_threshold  # [N]
    n_lin = lin_mask.sum().item()

    if n_lin == 0:
        return {
            "cross_section_roundness": roundness,
            "large_cross_section": large_cs,
            "small_cross_section": small_cs,
        }

    lin_idx = torch.where(lin_mask)[0]  # [n_lin]

    # Principal axis direction (largest eigenvalue) for linear points
    axis_dirs = eigenvectors[lin_idx, :, 0]  # [n_lin, 3]
    axis_dirs = F.normalize(axis_dirs, dim=-1)

    # Gather k-NN for linear points
    lin_knn = knn_idx[lin_idx]  # [n_lin, k]
    neighbors = coords[lin_knn]  # [n_lin, k, 3]
    lin_coords = coords[lin_idx].unsqueeze(1)  # [n_lin, 1, 3]
    centered = neighbors - lin_coords  # [n_lin, k, 3]

    # Project onto plane ⊥ to axis: p_proj = p - (p · axis) * axis
    dots = (centered * axis_dirs.unsqueeze(1)).sum(dim=-1, keepdim=True)  # [n_lin, k, 1]
    projected = centered - dots * axis_dirs.unsqueeze(1)  # [n_lin, k, 3]

    # 2D PCA on projected coordinates (still 3D vectors but effectively planar)
    cov_2d = projected.transpose(-1, -2) @ projected / projected.shape[1]  # [n_lin, 3, 3]
    mu_all, _ = torch.linalg.eigh(cov_2d.float())  # ascending [n_lin, 3]
    mu_all = mu_all.to(projected.dtype)
    # Take top-2 eigenvalues (3rd ≈ 0 since data is planar after projection)
    mu = mu_all[:, 1:].flip(-1).clamp(min=1e-10)  # descending [n_lin, 2]

    # Cross-section roundness: μ_min / μ_max
    cs_roundness = (mu[:, 1] / (mu[:, 0] + 1e-8)).clamp(0, 1)

    # Cross-section spread (diameter proxy)
    spread = torch.sqrt(mu.sum(dim=-1))  # [n_lin]
    cs_large = torch.sigmoid(kappa * (spread - tau_large_cs))
    cs_small = torch.sigmoid(kappa * (tau_small_cs - spread))

    # Write back to full-size arrays
    roundness[lin_idx] = cs_roundness
    large_cs[lin_idx] = cs_large
    small_cs[lin_idx] = cs_small

    return {
        "cross_section_roundness": roundness,
        "large_cross_section": large_cs,
        "small_cross_section": small_cs,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Section C: Pairwise Predicate Computation (Type 2)
# ═══════════════════════════════════════════════════════════════════════════


def sample_pairs_in_radius(
    coords: torch.Tensor,
    radius: float = 0.5,
    max_pairs: int = 4096,
    pair_rule_mode: str = "bidirectional",
) -> tuple:
    """Sample random point pairs within a spatial radius.

    Uses k-NN distances to find nearby pairs efficiently (avoids N² radius search).

    Args:
        coords: [N, 3] point coordinates.
        radius: Maximum distance for a valid pair.
        max_pairs: Budget — randomly subsample if more pairs exist.
        pair_rule_mode: "bidirectional" evaluates both x->y and y->x.
            "single_direction" preserves the pre-mathfix row<col behavior.

    Returns:
        (row, col): Tuple of [P] index tensors for the P sampled pairs.
    """
    N = coords.shape[0]
    device = coords.device

    # Use a moderate k to find candidate pairs
    if N < 2:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    # OLD: for N <= 32, batched_knn(..., k=N) called topk(N + 1),
    # which is impossible because only N points exist.
    # k_pairs = min(32, N)
    k_pairs = min(32, N - 1)
    knn_idx = batched_knn(coords, k=k_pairs)  # [N, k]
    knn_coords = coords[knn_idx]  # [N, k, 3]

    # Distances
    dists = torch.norm(knn_coords - coords.unsqueeze(1), dim=-1)  # [N, k]

    # Mask: within radius and not self (dist > 0)
    mask = (dists < radius) & (dists > 1e-8)

    # Collect valid pairs
    row_idx, col_local = torch.where(mask)  # both [P_total]
    col_idx = knn_idx[row_idx, col_local]  # map local k-NN index to global

    # Remove duplicate pairs (i,j) and (j,i): keep i < j
    keep = row_idx < col_idx
    row_idx, col_idx = row_idx[keep], col_idx[keep]

    if pair_rule_mode not in {"bidirectional", "single_direction"}:
        raise ValueError(
            "pair_rule_mode must be 'bidirectional' or 'single_direction', "
            f"got {pair_rule_mode!r}"
        )

    P = row_idx.shape[0]
    if pair_rule_mode == "bidirectional":
        # Pairwise implication rules are directional, so reserve half the
        # budget for reverse pairs below.
        pair_budget = max(1, max_pairs // 2)
    else:
        # Pre-mathfix behavior: sample up to max_pairs undirected pairs and
        # return only row < col, without evaluating the reverse implication.
        pair_budget = max_pairs

    if P > pair_budget:
        perm = torch.randperm(P, device=device)[:pair_budget]
        row_idx, col_idx = row_idx[perm], col_idx[perm]

    if pair_rule_mode == "bidirectional":
        # Evaluate both directions so rules such as
        # Floor(x) & Coplanarity(x,y) => Floor(y) do not depend on point index
        # ordering.
        row_idx, col_idx = (
            torch.cat([row_idx, col_idx], dim=0),
            torch.cat([col_idx, row_idx], dim=0),
        )

    return row_idx, col_idx


def compute_type2_predicates(
    coords: torch.Tensor,
    normals: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    kappa: float = 10.0,
    alpha: float = 2.0,
) -> dict:
    """Compute Type 2 pairwise predicates for sampled point pairs.

    Args:
        coords: [N, 3] point coordinates.
        normals: [N, 3] estimated normals from PCA.
        row: [P] indices of first point in each pair.
        col: [P] indices of second point in each pair.
        kappa: Temperature for Near predicate.
        alpha: Sharpness for normal agreement in Coplanarity.

    Returns:
        Dict with: coplanarity [P], near [P].
    """
    # Vectors and normals for pairs
    p1, p2 = coords[row], coords[col]  # [P, 3]
    # Defensive re-normalisation: PCA eigenvectors should already be unit length,
    # but we normalise again here so the pairwise predicates remain correct even
    # if the upstream normal source changes.
    n1 = F.normalize(normals[row], dim=-1)  # [P, 3]
    n2 = F.normalize(normals[col], dim=-1)  # [P, 3]
    v = p2 - p1  # [P, 3]

    # --- Coplanarity ---
    # Component 1: point offset ⊥ to normal
    v_norm_sq = (v * v).sum(dim=-1).clamp(min=1e-8)  # [P]
    v_dot_n = (v * n1).sum(dim=-1)  # [P]
    offset_term = 1.0 - (v_dot_n ** 2) / v_norm_sq  # [P]

    # Component 2: sign-invariant normal agreement.
    # Plane normals n and -n represent the same plane orientation, so use the
    # absolute cosine similarity rather than penalising opposite signs.
    n_dot = (n1 * n2).sum(dim=-1).clamp(-1, 1)  # [P]
    normal_agree = n_dot.abs() ** alpha  # [P]

    coplanarity = (offset_term * normal_agree).clamp(0, 1)

    # --- Near ---
    dist_sq = v_norm_sq
    near = torch.exp(-kappa * dist_sq)

    return {
        "coplanarity": coplanarity,
        "near": near,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Section D: Rule Evaluation
# ═══════════════════════════════════════════════════════════════════════════

# Class index mapping (0-indexed, alphabetical — matches Helios preprocessing)
CLASS = {
    "Beam": 0,
    "Cable_Tray": 1,
    "Ceiling": 2,
    "Clutter": 3,
    "Column": 4,
    "Door": 5,
    "Drainage_pipe": 6,
    "Duct": 7,
    "Floor": 8,
    "Pipe": 9,
    "Sprinkler": 10,
    "Wall": 11,
    "Window": 12,
}


def evaluate_rules_type1(
    probs: torch.Tensor,
    geo: dict,
    enabled_sets: set,
) -> list:
    """Evaluate Type 1 (single-point) rules.

    Args:
        probs: [N, 13] class probabilities (softmax of logits).
        geo: Dict of geometric predicates from compute_type1_predicates.
        enabled_sets: Set of enabled rule set names.

    Returns:
        List of (name, scalar_truth_value) tuples for active rules.
    """
    C = CLASS
    rules = []

    # Helper: extract class probability
    def cls(name):
        return probs[:, C[name]]

    v = geo["verticality"]
    h = geo["horizontality"]
    pl = geo["planarity"]
    li = geo["linearity"]
    sv = geo["surface_variation"]
    hz = geo["high_z"]
    lz = geo["low_z"]
    sn = geo["small_neighborhood"]

    # ── Set FWV: Floor-Wall-Ceiling Verticality ──────────────────────────
    if "FWV" in enabled_sets:
        # FWV1: Floor → ¬Verticality
        rules.append(("FWV1", p_mean_error(stable_implies(cls("Floor"), stable_not(v)))))
        # FWV2: Wall → Verticality
        rules.append(("FWV2", p_mean_error(stable_implies(cls("Wall"), v))))
        # FWV3: Ceiling → ¬Verticality
        rules.append(("FWV3", p_mean_error(stable_implies(cls("Ceiling"), stable_not(v)))))

    # ── Set EFWV: Extended (prevents shortcut) ───────────────────────────
    if "EFWV" in enabled_sets:
        # EFWV1: Verticality → Wall ∨ Column ∨ Door ∨ Window
        vert_classes = multi_or(cls("Wall"), cls("Column"), cls("Door"), cls("Window"))
        rules.append(("EFWV1", p_mean_error(stable_implies(v, vert_classes))))
        # EFWV2: ¬Verticality → Floor ∨ Ceiling ∨ Beam ∨ Duct ∨ Pipe ∨
        #         Cable_Tray ∨ Clutter ∨ Drainage_pipe ∨ Sprinkler
        horiz_classes = multi_or(
            cls("Floor"), cls("Ceiling"), cls("Beam"), cls("Duct"),
            cls("Pipe"), cls("Cable_Tray"), cls("Clutter"),
            cls("Drainage_pipe"), cls("Sprinkler"),
        )
        rules.append(("EFWV2", p_mean_error(stable_implies(stable_not(v), horiz_classes))))

    # ── Set HZ: Height-Zone constraints ──────────────────────────────────
    if "HZ" in enabled_sets:
        # HZ1: Ceiling → HighZ
        rules.append(("HZ1", p_mean_error(stable_implies(cls("Ceiling"), hz))))
        # HZ2: Floor → LowZ
        rules.append(("HZ2", p_mean_error(stable_implies(cls("Floor"), lz))))
        # HZ3: MEP → HighZ
        mep = multi_or(cls("Duct"), cls("Cable_Tray"), cls("Pipe"))
        rules.append(("HZ3", p_mean_error(stable_implies(mep, hz))))
        # HZ4: Beam → HighZ
        rules.append(("HZ4", p_mean_error(stable_implies(cls("Beam"), hz))))
        # HZ5: Sprinkler → HighZ
        rules.append(("HZ5", p_mean_error(stable_implies(cls("Sprinkler"), hz))))

    # ── Set EHZ: Extended Height-Zone ────────────────────────────────────
    if "EHZ" in enabled_sets:
        # EHZ1: LowZ → Floor ∨ Column ∨ Door ∨ Wall ∨ Clutter
        low_classes = multi_or(
            cls("Floor"), cls("Column"), cls("Door"), cls("Wall"), cls("Clutter"),
        )
        rules.append(("EHZ1", p_mean_error(stable_implies(lz, low_classes))))
        # EHZ2: HighZ → Ceiling ∨ Beam ∨ Duct ∨ Pipe ∨ Cable_Tray ∨
        #        Sprinkler ∨ Column ∨ Wall
        high_classes = multi_or(
            cls("Ceiling"), cls("Beam"), cls("Duct"), cls("Pipe"),
            cls("Cable_Tray"), cls("Sprinkler"), cls("Column"), cls("Wall"),
        )
        rules.append(("EHZ2", p_mean_error(stable_implies(hz, high_classes))))

    # ── Set MEP: MEP-specific geometry ───────────────────────────────────
    if "MEP" in enabled_sets:
        # MEP1: Pipe → Linearity
        rules.append(("MEP1", p_mean_error(stable_implies(cls("Pipe"), li))))
        # MEP2: Drainage → Linearity ∧ ¬Verticality ∧ ¬Horizontality (sloped)
        drain_geo = stable_and(li, stable_and(stable_not(v), stable_not(h)))
        rules.append(("MEP2", p_mean_error(stable_implies(cls("Drainage_pipe"), drain_geo))))
        # MEP3: Beam → ¬Planarity
        rules.append(("MEP3", p_mean_error(stable_implies(cls("Beam"), stable_not(pl)))))
        # MEP4: Sprinkler → Linearity
        rules.append(("MEP4", p_mean_error(stable_implies(cls("Sprinkler"), li))))

    # ── Set EMEP: Extended MEP ───────────────────────────────────────────
    if "EMEP" in enabled_sets:
        # EMEP1: Linearity → Pipe ∨ Drainage ∨ Duct ∨ Cable_Tray ∨ Beam ∨ Sprinkler
        lin_classes = multi_or(
            cls("Pipe"), cls("Drainage_pipe"), cls("Duct"),
            cls("Cable_Tray"), cls("Beam"), cls("Sprinkler"),
        )
        rules.append(("EMEP1", p_mean_error(stable_implies(li, lin_classes))))

    return rules


def evaluate_rules_type2(
    probs: torch.Tensor,
    geo: dict,
    pair_preds: dict,
    row: torch.Tensor,
    col: torch.Tensor,
    enabled_sets: set,
    use_near_for_spc: bool = False,
    use_near_for_espc: bool = False,
) -> list:
    """Evaluate Type 2 (pairwise) rules on sampled pairs.

    Args:
        probs: [N, 13] class probabilities.
        geo: Dict of Type 1 geometric predicates.
        pair_preds: Dict of pairwise predicates (coplanarity, near).
        row, col: [P] pair indices.
        enabled_sets: Set of enabled rule set names.

    Returns:
        List of (name, scalar_truth_value) tuples.
    """
    C = CLASS
    rules = []

    coplan = pair_preds["coplanarity"]  # [P]
    near = pair_preds["near"]  # [P]
    v = geo["verticality"]

    # Class probs at pair endpoints
    def cls_r(name):
        return probs[row, C[name]]

    def cls_c(name):
        return probs[col, C[name]]

    # ── Set SPC: Surface Planar Consistency ──────────────────────────────
    if "SPC" in enabled_sets:
        # SPC1: Floor(x) ∧ Coplanarity(x,y) ⇒ Floor(y)
        spc1_ant = stable_and(cls_r("Floor"), coplan)
        if use_near_for_spc:
            spc1_ant = stable_and(spc1_ant, near)
        rules.append(("SPC1", p_mean_error(stable_implies(spc1_ant, cls_c("Floor")))))

        # SPC2: Ceiling(x) ∧ Coplanarity(x,y) ⇒ Ceiling(y)
        spc2_ant = stable_and(cls_r("Ceiling"), coplan)
        if use_near_for_spc:
            spc2_ant = stable_and(spc2_ant, near)
        rules.append(("SPC2", p_mean_error(stable_implies(spc2_ant, cls_c("Ceiling")))))

        # SPC3: Wall(x) ∧ Coplanarity(x,y) ∧ Verticality(x) ⇒ Wall(y)
        spc3_ant = stable_and(stable_and(cls_r("Wall"), coplan), v[row])
        if use_near_for_spc:
            spc3_ant = stable_and(spc3_ant, near)
        rules.append(("SPC3", p_mean_error(stable_implies(spc3_ant, cls_c("Wall")))))

        # SPC4: Floor(x) ∧ Coplanarity(x,y) ⇒ ¬Ceiling(y)
        spc4_ant = stable_and(cls_r("Floor"), coplan)
        if use_near_for_spc:
            spc4_ant = stable_and(spc4_ant, near)
        rules.append(("SPC4", p_mean_error(stable_implies(spc4_ant, stable_not(cls_c("Ceiling"))))))

    # ── Set ESPC: Extended coplanarity ───────────────────────────────────
    if "ESPC" in enabled_sets:
        # ESPC1: Floor(x) ∧ Floor(y) ⇒ Coplanarity(x,y)
        espc1_ant = stable_and(cls_r("Floor"), cls_c("Floor"))
        if use_near_for_espc:
            espc1_ant = stable_and(espc1_ant, near)
        rules.append(("ESPC1", p_mean_error(stable_implies(espc1_ant, coplan))))

        # ESPC2: Ceiling(x) ∧ Ceiling(y) ⇒ Coplanarity(x,y)
        espc2_ant = stable_and(cls_r("Ceiling"), cls_c("Ceiling"))
        if use_near_for_espc:
            espc2_ant = stable_and(espc2_ant, near)
        rules.append(("ESPC2", p_mean_error(stable_implies(espc2_ant, coplan))))

    return rules


def evaluate_rules_type3(
    probs: torch.Tensor,
    geo: dict,
    cs: dict,
    enabled_sets: set,
) -> list:
    """Evaluate Type 3 (cross-section) rules for MEP differentiation.

    Args:
        probs: [N, 13] class probabilities.
        geo: Dict of Type 1 predicates (includes linearity).
        cs: Dict of Type 3 cross-section predicates.
        enabled_sets: Set of enabled rule set names.

    Returns:
        List of (name, scalar_truth_value) tuples.
    """
    C = CLASS
    rules = []

    def cls(name):
        return probs[:, C[name]]

    rnd = cs["cross_section_roundness"]
    lg = cs["large_cross_section"]
    sm = cs["small_cross_section"]
    sv = geo["surface_variation"]
    li = geo["linearity"]

    # ── Set CSD: Cross-Section Differentiation (forward) ─────────────────
    if "CSD" in enabled_sets:
        # CSD1: Pipe → round
        rules.append(("CSD1", p_mean_error(stable_implies(cls("Pipe"), rnd))))
        # CSD2: Cable_Tray → ¬round
        rules.append(("CSD2", p_mean_error(stable_implies(cls("Cable_Tray"), stable_not(rnd)))))
        # CSD3: Sprinkler → round ∧ SmallCrossSection
        rules.append(("CSD3", p_mean_error(stable_implies(cls("Sprinkler"), stable_and(rnd, sm)))))
        # CSD4: Duct → LargeCrossSection
        rules.append(("CSD4", p_mean_error(stable_implies(cls("Duct"), lg))))
        # CSD5: Drainage → round
        rules.append(("CSD5", p_mean_error(stable_implies(cls("Drainage_pipe"), rnd))))
        # CSD6: Cable_Tray → ¬SurfaceVariation
        rules.append(("CSD6", p_mean_error(stable_implies(cls("Cable_Tray"), stable_not(sv)))))
        # CSD7: Pipe → SurfaceVariation
        rules.append(("CSD7", p_mean_error(stable_implies(cls("Pipe"), sv))))
        # CSD8: Sprinkler → SurfaceVariation
        rules.append(("CSD8", p_mean_error(stable_implies(cls("Sprinkler"), sv))))

    # ── Set ECSD: Extended Cross-Section (reverse) ───────────────────────
    if "ECSD" in enabled_sets:
        # ECSD1: Round ∧ Large ∧ Linear → Duct ∨ Pipe
        ecsd1_ant = stable_and(rnd, stable_and(lg, li))
        ecsd1_con = multi_or(cls("Duct"), cls("Pipe"))
        rules.append(("ECSD1", p_mean_error(stable_implies(ecsd1_ant, ecsd1_con))))

        # ECSD2: Round ∧ Small ∧ Linear → Sprinkler ∨ Drainage
        ecsd2_ant = stable_and(rnd, stable_and(sm, li))
        ecsd2_con = multi_or(cls("Sprinkler"), cls("Drainage_pipe"))
        rules.append(("ECSD2", p_mean_error(stable_implies(ecsd2_ant, ecsd2_con))))

        # ECSD3: ¬Round ∧ Linear → Cable_Tray ∨ Duct
        ecsd3_ant = stable_and(stable_not(rnd), li)
        ecsd3_con = multi_or(cls("Cable_Tray"), cls("Duct"))
        rules.append(("ECSD3", p_mean_error(stable_implies(ecsd3_ant, ecsd3_con))))

        # ECSD4: Large ∧ Linear ∧ ¬SurfaceVariation → Duct ∨ Cable_Tray
        ecsd4_ant = stable_and(lg, stable_and(li, stable_not(sv)))
        ecsd4_con = multi_or(cls("Duct"), cls("Cable_Tray"))
        rules.append(("ECSD4", p_mean_error(stable_implies(ecsd4_ant, ecsd4_con))))

    return rules


# ═══════════════════════════════════════════════════════════════════════════
# Section E: Main LTN Loss Module
# ═══════════════════════════════════════════════════════════════════════════

# Rule sets grouped by implementation phase
PHASE_SETS = {
    1: {"FWV", "EFWV", "HZ", "SPC"},
    2: {"FWV", "EFWV", "HZ", "EHZ", "MEP", "SPC"},
    3: {"FWV", "EFWV", "HZ", "EHZ", "MEP", "EMEP", "SPC", "ESPC"},
    4: {"FWV", "EFWV", "HZ", "EHZ", "MEP", "EMEP", "SPC", "ESPC", "CSD", "ECSD"},
}

# Which sets require Type 2 (pairwise) computation
TYPE2_SETS = {"SPC", "ESPC"}
# Which sets require Type 3 (cross-section) computation
TYPE3_SETS = {"CSD", "ECSD"}


class LTNLoss(nn.Module):
    """Logic Tensor Network loss for neuro-symbolic point cloud segmentation.

    Evaluates differentiable FOL rules on softmax class probabilities and
    coordinate-derived geometric predicates. Returns L_LTN = 1 - SatAgg(rules).

    Args:
        k: Number of nearest neighbors for PCA predicates.
        p: pMeanError exponent.
        kappa: Sigmoid temperature for soft thresholds.
        tau_high: Relative z threshold for HighZ.
        tau_low: Relative z threshold for LowZ.
        tau_small: Point count threshold for SmallNeighborhood.
        radius_for_density: Radius for density estimation.
        max_pairs: Maximum point pairs for Type 2 rules.
        pair_radius: Spatial radius for pair sampling.
        lin_threshold: Linearity gate for Type 3 predicates.
        tau_large_cs: LargeCrossSection threshold (meters).
        tau_small_cs: SmallCrossSection threshold (meters).
        phase: Implementation phase (1-4), determines default rule sets.
        enabled_sets: Explicit list of rule set names. Overrides phase if provided.
        use_near_for_spc: Add fuzzy Near(x,y) to SPC antecedents.
        use_near_for_espc: Add fuzzy Near(x,y) to ESPC antecedents.
    """

    def __init__(
        self,
        k: int = 20,
        p: float = 2.0,
        kappa: float = 10.0,
        tau_high: float = 0.7,
        tau_low: float = 0.3,
        tau_small: int = 50,
        radius_for_density: float = 0.1,
        max_pairs: int = 4096,
        pair_radius: float = 0.5,
        lin_threshold: float = 0.3,
        tau_large_cs: float = 0.15,
        tau_small_cs: float = 0.04,
        phase: int = 1,
        enabled_sets: list = None,
        pair_rule_mode: str = "bidirectional",
        use_near_for_spc: bool = False,
        use_near_for_espc: bool = False,
    ):
        super().__init__()
        self.k = k
        self.p = p
        self.kappa = kappa
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.tau_small = tau_small
        self.radius_for_density = radius_for_density
        self.max_pairs = max_pairs
        self.pair_radius = pair_radius
        self.lin_threshold = lin_threshold
        self.tau_large_cs = tau_large_cs
        self.tau_small_cs = tau_small_cs
        if pair_rule_mode not in {"bidirectional", "single_direction"}:
            raise ValueError(
                "pair_rule_mode must be 'bidirectional' or "
                f"'single_direction', got {pair_rule_mode!r}"
            )
        self.pair_rule_mode = pair_rule_mode
        self.use_near_for_spc = use_near_for_spc
        self.use_near_for_espc = use_near_for_espc

        # Determine active rule sets
        if enabled_sets is not None:
            self.enabled_sets = set(enabled_sets)
        else:
            self.enabled_sets = PHASE_SETS.get(phase, PHASE_SETS[1])

        # Precompute which computation types are needed
        self.need_type2 = bool(self.enabled_sets & TYPE2_SETS)
        self.need_type3 = bool(self.enabled_sets & TYPE3_SETS)

    def forward(
        self,
        logits: torch.Tensor,
        coords: torch.Tensor,
        offset: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute LTN loss.

        Args:
            logits: [N, 13] raw segmentation logits.
            coords: [N, 3] point coordinates.
            offset: [B] cumulative point counts per sample in the batch
                    (Pointcept convention). If None, treats all points as
                    a single sample.

        Returns:
            Scalar loss: 1 - SatAgg(all_active_rules), averaged over samples.
            Returns 0 with grad if no rules can be evaluated.
        """
        if offset is None:
            return self._forward_single(logits, coords)

        # Process each sample in the batch independently to avoid
        # cross-sample k-NN contamination and incorrect z_rel ranges.
        losses = []
        start = 0
        for i in range(offset.shape[0]):
            end = offset[i].item()
            n_i = end - start
            if n_i < self.k + 1:
                start = end
                continue
            loss_i = self._forward_single(
                logits[start:end], coords[start:end]
            )
            losses.append(loss_i)
            start = end

        if len(losses) == 0:
            return logits.sum() * 0.0

        return torch.stack(losses).mean()

    def _forward_single(
        self,
        logits: torch.Tensor,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """Compute LTN loss for a single sample (no batch mixing).

        Args:
            logits: [N, 13] raw segmentation logits for one sample.
            coords: [N, 3] point coordinates for one sample.

        Returns:
            Scalar loss: 1 - SatAgg(all_active_rules).
        """
        N = logits.shape[0]

        # Guard: need enough points for k-NN
        if N < self.k + 1:
            return logits.sum() * 0.0

        # Class probabilities
        probs = F.softmax(logits, dim=-1)  # [N, 13]

        # ── Step 1: k-NN (shared across all predicate types) ──
        knn_idx = batched_knn(coords, k=self.k)  # [N, k]

        # ── Step 2: Type 1 predicates ──
        geo = compute_type1_predicates(
            coords, knn_idx,
            kappa=self.kappa,
            tau_high=self.tau_high,
            tau_low=self.tau_low,
            tau_small=self.tau_small,
            radius_for_density=self.radius_for_density,
        )

        # ── Step 3: Type 1 rules ──
        all_rules = evaluate_rules_type1(probs, geo, self.enabled_sets)

        # ── Step 4: Type 2 pairwise (if needed) ──
        if self.need_type2:
            row, col = sample_pairs_in_radius(
                coords,
                radius=self.pair_radius,
                max_pairs=self.max_pairs,
                pair_rule_mode=self.pair_rule_mode,
            )
            if row.shape[0] > 0:
                pair_preds = compute_type2_predicates(
                    coords, geo["_normals"], row, col, kappa=self.kappa,
                )
                type2_rules = evaluate_rules_type2(
                    probs, geo, pair_preds, row, col, self.enabled_sets,
                    use_near_for_spc=self.use_near_for_spc,
                    use_near_for_espc=self.use_near_for_espc,
                )
                all_rules.extend(type2_rules)

        # ── Step 5: Type 3 cross-section (if needed) ──
        if self.need_type3:
            cs = compute_type3_predicates(
                coords, knn_idx, geo["_eigenvectors"], geo["linearity"],
                lin_threshold=self.lin_threshold,
                kappa=self.kappa,
                tau_large_cs=self.tau_large_cs,
                tau_small_cs=self.tau_small_cs,
            )
            type3_rules = evaluate_rules_type3(probs, geo, cs, self.enabled_sets)
            all_rules.extend(type3_rules)

        # ── Step 6: Aggregate ──
        if len(all_rules) == 0:
            return logits.sum() * 0.0

        rule_values = [rv for _, rv in all_rules]
        satisfaction = sat_agg(*rule_values, p=self.p)

        # Loss = 1 - satisfaction (minimize → maximize satisfaction)
        loss = 1.0 - satisfaction

        return loss

    def get_rule_satisfactions(
        self,
        logits: torch.Tensor,
        coords: torch.Tensor,
        offset: torch.Tensor = None,
    ) -> dict:
        """Evaluate all rules and return individual satisfaction values.

        Useful for logging / debugging / ablation analysis.
        Same logic as forward() but returns the dict instead of scalar loss.
        If offset is provided, evaluates on the first sample only.
        """
        # For debugging, just use the first sample if batched
        if offset is not None:
            end = offset[0].item()
            logits = logits[:end]
            coords = coords[:end]

        N = logits.shape[0]
        if N < self.k + 1:
            return {}

        probs = F.softmax(logits, dim=-1)
        knn_idx = batched_knn(coords, k=self.k)
        geo = compute_type1_predicates(
            coords, knn_idx, kappa=self.kappa,
            tau_high=self.tau_high, tau_low=self.tau_low,
            tau_small=self.tau_small, radius_for_density=self.radius_for_density,
        )
        all_rules = evaluate_rules_type1(probs, geo, self.enabled_sets)

        if self.need_type2:
            row, col = sample_pairs_in_radius(
                coords,
                radius=self.pair_radius,
                max_pairs=self.max_pairs,
                pair_rule_mode=self.pair_rule_mode,
            )
            if row.shape[0] > 0:
                pair_preds = compute_type2_predicates(
                    coords, geo["_normals"], row, col, kappa=self.kappa,
                )
                all_rules.extend(
                    evaluate_rules_type2(
                        probs, geo, pair_preds, row, col, self.enabled_sets,
                        use_near_for_spc=self.use_near_for_spc,
                        use_near_for_espc=self.use_near_for_espc,
                    )
                )

        if self.need_type3:
            cs = compute_type3_predicates(
                coords, knn_idx, geo["_eigenvectors"], geo["linearity"],
                lin_threshold=self.lin_threshold, kappa=self.kappa,
                tau_large_cs=self.tau_large_cs, tau_small_cs=self.tau_small_cs,
            )
            all_rules.extend(
                evaluate_rules_type3(probs, geo, cs, self.enabled_sets)
            )

        return {name: val.item() for name, val in all_rules}
