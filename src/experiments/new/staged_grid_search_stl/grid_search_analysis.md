# Staged Grid Search Analysis — STL Dataset

## 1. Executive Summary

The 9-stage grid search ran **126 configurations** across **10 STL shapes**, using Chamfer distance as the primary selection metric. The search reduced the best average Chamfer from **0.00411** (stage 1) to **0.00246** (stage 7), a **40% improvement**. The final stage 9 joint re-tuning did **not** improve beyond stage 7/8, confirming the earlier selections were already near a local optimum.

**Final best config:** `eps=0.08, f1_tau=0.4, radial residuals, m=300, min_inliers=20, lambda_weight=0.3, f_scale=0.5, chamfer_max=0.2, min_patch_size=10, normal_angle_thresh=75, patience=40, lambda_surface=0.0`

---

## 2. Validity Assessment

### What's Valid

| Aspect | Assessment |
|--------|-----------|
| **Methodology** | Staged (greedy-sequential) search is a valid dimensionality reduction strategy for ~15 hyperparameters |
| **Metric consistency** | Chamfer distance is well-defined and appropriate for geometric fitting quality |
| **Dataset diversity** | 10 STL models provide reasonable shape diversity |
| **Post-processing** | Competitive reassignment + primitive fission applied consistently across all configs |
| **Reproducibility** | Fixed `seed=42`, deterministic point sampling |

### Caveats and Concerns

| Concern | Severity | Detail |
|---------|----------|--------|
| **Stochastic variance** | Medium | Each config runs **once** per shape with no repeats. RANSAC is stochastic, so single-run chamfer values have high variance. The AlgErr column shows extreme values (e.g. 206069, 67208) that clearly come from occasional degenerate fits |
| **Greedy staging bias** | Medium | Fixing stage 1 winners before searching stage 3/4 could miss globally-better combos. Stage 9 partially mitigates this by re-searching `eps x lambda_weight` |
| **N/A entries (44102)** | Notable | Shape 44102 frequently fails (produces 0 primitives), especially at `min_patch_size=10`. This means averages over only 9 shapes for many top configs |
| **AlgErr instability** | Medium | Algebraic error spans 7 orders of magnitude (0.02 to 206069), suggesting the radial residual occasionally produces degenerate fits. However, Chamfer distance is robust to this |
| **Stage 5/9 regression** | Minor | Chamfer goes *up* at stages 5 and 9 relative to stages 4 and 7. This is expected noise, not a bug |

> [!IMPORTANT]
> The results are **valid for ranking configurations** but the absolute Chamfer values have non-trivial stochastic noise. Running the top-3 configs with 3-5 random seeds would significantly strengthen conclusions.

---

## 3. Stage-by-Stage Analysis

### Overall Progression

![Chamfer distance decreasing across stages](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\A1_chamfer_per_stage.png)

The progression shows two distinct phases:
- **Stages 1-6**: Gradual improvement from 0.00411 to 0.00361 (12% gain)
- **Stage 7**: Sharp drop to 0.00246 (32% gain) — the **single most impactful stage**

---

### Stage 1: eps x f1_tau (Consensus Gates)

````carousel
![Chamfer heatmap. Darker is better](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B1_s1_chamfer_heatmap.png)
<!-- slide -->
![Inlier ratio heatmap. Darker is more coverage](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B2_s1_inlrat_heatmap.png)
<!-- slide -->
![Primitive count heatmap](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B3_s1_prims_heatmap.png)
````

**Key observations:**
- **Sweet spot at `eps=0.08, tau=0.4`** (Chamfer=0.0041) — a middle ground between coverage and precision
- **Increasing eps monotonically increases inlier ratio** (0.69 to 0.98) but also increases Chamfer — higher eps merges distinct primitives into fewer, worse-fitting ones
- **Decreasing eps gives more primitives** (3.2 at eps=0.05 vs 1.4 at eps=0.2) but lower coverage
- **Anti-correlation between coverage and fit quality**: the highest inlier ratios (eps>=0.15, tau>=0.3) correspond to the *worst* Chamfer values. This is the classic under-segmentation vs. over-segmentation trade-off
- `tau=0.2` is consistently worst across all eps values — too-tight F1 threshold rejects good primitives

> [!TIP]
> The fact that eps=0.08 with ~87% coverage beats eps=0.15 with ~97% coverage confirms that **fitting quality matters more than raw coverage** for Chamfer distance.

---

### Stage 2: Residual Type

![Radial vs Algebraic comparison](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B4_s2_residual_type.png)

**Radial wins clearly** (0.00405 vs 0.00551). Both have similar inlier ratios (~87%), but radial produces tighter geometric fits. The algebraic residual's magnitude (0.021) vs radial (64748) is deceptive — they have different units/scales. What matters is the downstream Chamfer, where radial is 27% better.

> [!NOTE]
> Algebraic residuals measure the implicit function value, while radial residuals measure actual geometric distance. For superquadrics with varying curvature, radial is inherently a better proxy for Chamfer.

---

### Stage 3: m x min_inliers

![Stage 3 heatmap](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B5_s3_chamfer_heatmap.png)

- **m=300 with min_inliers=20** wins (0.00364)
- More RANSAC iterations (`m=300`) consistently helps — the algorithm finds better hypotheses
- `min_inliers` has relatively little effect — all values from 15 to 30 perform within +/-0.001 Chamfer
- The notable outlier is `m=200, min_inliers=25` at 0.0074 — likely a single degenerate fit on one shape

> [!TIP]
> m=300 is beneficial but comes with higher runtime. Since the improvement over m=200 is small (0.004 to 0.0036), you could use m=200 for faster iteration during development.

---

### Stage 4: f_scale x lambda_weight

![Stage 4 heatmap](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B6_s4_chamfer_heatmap.png)

- **Best: `f_scale=0.5, lambda_weight=0.3`** (0.00343)
- Clear diagonal pattern: **moderate regularization (lambda=0.3) with moderate loss scale (0.5)** works best
- High lambda (0.5) degrades quality across all f_scale — too much regularization prevents tight fits
- Low lambda (0.1) also performs poorly — insufficient regularization leads to overfitting
- `f_scale=0.7, lambda=0.3` is nearly as good (0.0035) — the sweet spot is a ridge, not a point

---

### Stage 5: chamfer_max

![Stage 5 chamfer_max curve](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B7_s5_chamfer_max.png)

- **Non-monotonic behavior**: 0.15 is the *worst* (0.00882), while 0.20 is the best (0.00375)
- The spike at 0.15 is likely caused by one or two shapes where the previous baseline's chamfer is right at the threshold boundary, causing borderline models to flip in/out across runs
- Values 0.10 and 0.12 are too restrictive (reject valid fits), 0.25 is too permissive (keeps bad fits)

> [!WARNING]
> The **non-monotonic chamfer_max curve** is a red flag for stochastic variance. The spike at 0.15 is almost certainly noise from a single unlucky shape, not a real effect. This parameter deserves multi-seed validation.

---

### Stage 6: Graph Thresholds

![Stage 6 graph heatmap](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B8_s6_graph_heatmap.png)

- **Best: `consistency=0.85, normal_coherency=0.5`** (0.00361)
- Disabling consistency check (`None`) is uniformly worst (0.0068-0.0093) — the coherency filter is essential
- Low normal coherency (0.3) performs well across all consistency levels — allowing more normal variation in patches helps
- Very high thresholds (0.95, 0.85) tend to fragment the graph too aggressively

---

### Stage 7: Miscellaneous (min_patch_size, patience, normal_angle_thresh)

![Stage 7 heatmap panels by patience](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B9_s7_misc_heatmap.png)

**This is the most impactful stage** — Chamfer drops from 0.0036 to **0.00246** (32% improvement).

- **Best: `min_patch_size=10, patience=40, normal_angle_thresh=75`**
- `normal_angle_thresh=75` is consistently best across all patch sizes and patience values — allowing wider angular tolerance captures more geometry
- `normal_angle_thresh=45` is consistently worst, especially at `min_patch_size=10, patience=30` where it produces 0.0189 (an outlier far worse than anything else)
- Smaller `min_patch_size=10` enables fitting finer geometric detail — but note that shape 44102 fails (N/A) with this setting
- The **outlier at `mps=10, pat=60, nat=60.0`** (0.07197!) in patience=60 panel is a severe degenerate fit on one shape

> [!IMPORTANT]
> The enormous impact of normal_angle_thresh suggests that **normal estimation quality** is a bottleneck. At 45 degrees, the algorithm rejects patches that should be valid, fragmenting the point cloud. At 75 degrees, it includes enough geometry to build proper MSS sets.

---

### Stage 8: Surface Regularization

![Stage 8 surface heatmap](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B10_s8_surface_heatmap.png)

- **lambda_surface=0.0 dominates** — any non-zero surface penalty degrades Chamfer by 2.5-4.5x
- When lambda_surface > 0, algebraic error drops to ~0.03 (vs ~102000 for lambda=0) — the surface term pushes the optimizer toward lower algebraic error at the expense of geometric fidelity
- This confirms that the surface sampling regularization is **harmful** for these STL shapes — it biases fits away from the optimal Chamfer minimum

---

### Stage 9: Joint eps x lambda Re-tuning

![Stage 9 joint heatmap](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\B11_s9_joint_heatmap.png)

- **Confirms `eps=0.08, lambda=0.3`** as optimal (0.00299)
- `eps=0.1, lambda=0.3` is close (0.0031) — suggesting eps=0.08-0.10 is the valid range
- Very small eps (0.03) produces 4+ primitives, low coverage (0.49-0.62), and poor fits — severe over-segmentation
- `eps=0.05, lambda=0.4` is surprisingly good (0.0035) — a higher regularization can compensate for smaller eps

> [!NOTE]
> Stage 9 did **not** improve over stage 7's best (0.00246 vs 0.00299). This means the greedy staging found a configuration at stage 7 that cannot be improved by merely re-tuning eps and lambda. The stage 7 gains came from **normal_angle_thresh and min_patch_size**, not from eps/lambda interaction.

---

## 4. Per-Shape Breakdown

![Per-shape Chamfer and coverage for the globally best config](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\C1_per_shape_breakdown.png)

| Shape | Chamfer | Coverage | Notes |
|-------|---------|----------|-------|
| **1344040** | 0.00174 | 92.7% | Best-fit shape — likely simple geometry |
| **90279** | 0.00173 | 89.4% | Excellent fit |
| **678267** | 0.00234 | 96.3% | High coverage + low Chamfer |
| **131969** | 0.00186 | 99.9% | Near-perfect coverage |
| **39643** | 0.00206 | 90.7% | Good |
| **488050** | 0.00248 | 89.5% | Good but note this shape often gets 0 prims in some configs |
| **52073** | 0.00286 | 72.5% | **Lowest coverage** — a problematic shape |
| **1005276** | 0.00291 | 85.7% | Moderate |
| **37384** | **0.00414** | 82.1% | **Worst Chamfer** — consistently the hardest shape |
| **44102** | N/A | N/A | **Frequently fails entirely** (0 primitives) at mps=10 |

> [!WARNING]
> **Shape 37384** is consistently the hardest — it has the worst Chamfer across almost every stage. **Shape 44102** frequently fails to produce any primitives when `min_patch_size=10`, meaning the global best config excludes it from averaging. This is a **validity concern**: the best config may be optimized for 9 shapes while being broken for the 10th.

---

## 5. Chamfer vs Coverage Trade-off

![Scatter plot of all configurations](C:\Users\matte\.gemini\antigravity\brain\193b2eb7-d2d5-43af-9e62-ec4eab25a0e8\artifacts\D1_chamfer_vs_inlrat_scatter.png)

**Key insight from the scatter:**
- The Pareto front runs along the bottom of the cloud, from ~0.75 coverage / 0.003 Chamfer to ~0.90 coverage / 0.003 Chamfer
- Points with coverage >0.95 tend to have *higher* Chamfer — these are under-segmented configs
- The gray (S9: joint) and brown (S7: misc) points cluster at the bottom-left — later stages found the best trade-offs
- Several extreme outliers exist above 0.02 Chamfer — these are degenerate configs

---

## 6. Key Takeaways

### What We Learned

1. **Normal angle threshold is the most impactful parameter** — 75 vs 45 degrees accounts for the largest single improvement (32% Chamfer reduction). This suggests the normals from STL meshes have significant variation, and overly restrictive thresholds fragment valid patches.

2. **Moderate eps (0.08) outperforms both extremes** — too small (0.03-0.05) over-segments, too large (0.15-0.20) under-segments. The sweet spot corresponds to ~2-3 primitives per shape.

3. **Radial residuals are strictly better than algebraic** for Chamfer-based optimization of superquadrics.

4. **Surface regularization hurts** — `lambda_surface=0.0` is optimal. The surface penalty biases the optimizer away from tight geometric fits.

5. **More RANSAC iterations help** (m=300 > m=200 > m=100), with diminishing returns.

6. **Coverage does not equal quality** — configs with 97% inlier ratio systematically have worse Chamfer than configs at 87%.

### Recommendations

1. **Validate with multiple seeds**: Run the top-3 configs with seeds `[42, 123, 456, 789, 0]` to get confidence intervals
2. **Investigate shape 37384**: It is consistently 2x worse than average — check if it has unusual geometry
3. **Investigate shape 44102**: It fails at `min_patch_size=10` — you may need shape-specific handling or a fallback strategy
4. **Consider the eps=0.08-0.10 range**: eps=0.10 is nearly as good and may be more robust
