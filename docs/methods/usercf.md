# M07 · User-based Collaborative Filtering — Research, Design & Scope Approval

**Current usage.** TV1 accepted [S01](#s01--checkpoint-simplification) as the current checkpoint workflow. Reuse compatible prepared data via [D04](../15_shared_data_contract.md), configure from `configs/models/usercf.json`, and follow [E01](e01.md) for validation. See the [roadmap](../08_roles_and_roadmap.md#current-implementation-status) for integration status. The M03-A and M07-A–E sections below record historical research and release evidence. The M07-E checkpoint guarantees, pinned E01 replay, platform checks and release checklist describe that stage. Follow S01 and the [current quality gates](../13_quality.md) for subsequent tasks.

**M07-A.2 — scope approved, design provisionally approved by TV1** · 21/12/2026 ·
`feat/m07-usercf` · canonical model ID `usercf` · decision [D014](../12_decisions.md).
TV1 accepted the original M03-A research/design and M03-A.1 roadmap audit as
historical evidence for M07. The approved benchmark scope includes eight models,
with M03 FP-Growth retained under TV2 and UserCF assigned to TV1. M07-B requires
explicit approval of this reconciled design deliverable.

## Historical provenance — M03-A and M03-A.1

**M03-A research completed and submitted for design review** · TV1 · 21/12/2026 ·
historical branch `feat/m03-usercf` · base
`e235b20729439e0fff1be86a4c36388aae48edf1` (merge PR #4, M02). Origin was
fetched, M02 commit `2ab84c2ec3eb48a9ce0a978fe09a3d6ff5a497b4` was verified
as an ancestor of origin/main, and clean local main was fast-forwarded before
branch creation. This phase proposes binary user cosine, co-positive shrinkage,
query-user row pruning, and similarity-weighted positive votes. The research
hypothesis is that users with similar train preferences provide useful additional
personalization beyond [M01](pop.md) and [M02](itemcf.md) under the same
evaluation protocol (RQ1/RQ4). Model fitting, ranking-quality measurements and
hyperparameter selection await subsequent phases.

**M03-A.1 read-only roadmap audit** inspected original planning commit `6dd28b1`,
the seven planned model IDs on main and E01 at `be13a3f1feb54a009cfebb0ee5601d5bb2209fe7`.
It identified M03 as FP-Growth, TV2, and found UserCF absent from the original
scope. It recommended preserving the seven methods and assigning UserCF M07 with
model ID `usercf`. TV1 accepted this recommendation and approved the eight-model
scope in M07-A.2. The research and data profiling below were carried forward from
M03-A without re-execution or alteration of measured results.

## Research findings and applicability

MovieLens records explicit ratings. D04 converts ratings ≥4 to binary positive
feedback for the main Top-N task. An absent positive can represent either a low
rating or a movie the user has never rated. Observed history is separately retained
for candidate filtering. UserCF transfers evidence from other users' liked movies.
ItemCF transfers evidence from the query user's liked movies through item-item
relationships. This makes UserCF a meaningful additional neighborhood baseline.

| Reference consulted | Finding relevant to UserCF | Transfer to this project |
|---|---|---|
| Breese, Heckerman & Kadie (1998), *Empirical Analysis of Predictive Algorithms for Collaborative Filtering*, UAI, pp. 43–52 | User correlation and vector similarity are established memory-based approaches, with relative performance depending on data and prediction objectives. | Their explicit-vote prediction results do not establish the best metric for thresholded temporal Top-N. [Publication](https://www.microsoft.com/en-us/research/publication/empirical-analysis-of-predictive-algorithms-for-collaborative-filtering/) · [paper](https://arxiv.org/abs/1301.7363) |
| Herlocker, Konstan & Riedl (2002), *An Empirical Analysis of Design Choices in Neighborhood-Based Collaborative Filtering Algorithms*, Information Retrieval 5, 287–310 | Analyzes similarity, selection and prediction combination independently and finds that downweighting similarities estimated from small numbers of shared ratings helps rating prediction. | Shared **positive** counts and shrinkage parameters below are project-specific adaptations. [DOI](https://doi.org/10.1023/A:1020443909834) · [article](https://ptacts.uspto.gov/ptacts/public-informations/petitions/1522255/download-documents?artifactId=LwS94lxfTsNQdH4-vxVOfB19G3N67p6cLmQH1lkTPMFOPs9NKIhGKrM) |
| Nikolakopoulos, Ning, Desrosiers & Karypis (2021), *Trust your neighbors*, §§3.1–3.2, 4.2–4.3 | Reviews weighted prediction, cosine and Pearson, support weighting (Eq. 23), continuous shrinkage (Eq. 25) and neighborhood truncation. Smaller stored neighborhoods trade coverage for resource savings. | The proposed aggregation uses binary votes and a fixed neighbor list per query. Rating prediction normalization requires different evidence. [Full text](https://arxiv.org/pdf/2109.04584) |
| Gantner (2012), *Supervised Machine Learning Methods for Item Recommendation*, §2.3, pp. 32–34 | Describes user-neighborhood ranking for positive-only feedback and Jaccard, cosine and correlation. | Supports comparing set and vector metrics. We preselect neighbors globally per query to bound scoring cost. [Thesis](https://d-nb.info/1036376222/34#page=32) |
| Hu, Koren & Volinsky (2008), *Collaborative Filtering for Implicit Feedback Datasets*, §4 | Binarizes preferences and models different levels of confidence in observed and missing preferences. | Motivates binary representation and caution interpreting zeros. Their estimator is matrix factorization with a confidence-weighted loss. UserCF uses a neighborhood heuristic. [DOI](https://doi.org/10.1109/ICDM.2008.22) · [paper](https://samuel-deng.github.io/math4ml_su24/project/Hu_et_al.pdf) |
| Anelli, Bellogín, Di Noia, Jannach & Pomo (2022), *Top-N Recommendation Algorithms: A Quest for the State-of-the-Art*, §§3–4, Table 4 and Appendix | UserKNN was competitive with other models and exceeded ItemKNN in the study's ML-1M comparison. Similarity and neighborhood settings varied across datasets (the selected ML-1M UserKNN used correlation). | Motivates a direct comparison under D04, whose split and tuning plan determine our own settings and results. [DOI](https://doi.org/10.1145/3503252.3531292) · [paper](https://arxiv.org/pdf/2203.01155) |
| RecBole v1.1.1, `ComputeSimilarity` in ItemKNN | Technical reference for blockwise dot products, user/item-axis selection and bounded neighbor retention. | Its shrinkage adds a term to the norm denominator, whereas M07 uses a co-count multiplier. Orientation and tie handling must follow our contract. Reference only, with original local implementation using installed NumPy/SciPy. [Versioned source](https://recbole.io/docs/v1.1.1/_modules/recbole/model/general_recommender/itemknn.html) |

These references motivate the choices and acknowledge competing approaches. The
specific defaults, precision, block layout, supported-score policy and validation
gates below are engineering proposals based on D04 and the measured train profile.

## Similarity and aggregation alternatives

Let $U,I$ denote train user and movie counts, $R$ the sparse train ratings matrix,
$O_u$ the set of all train-rated movies of user $u$, and $H_u$ the positive set.
Define $X_{ui}=\mathbf{1}\{i\in H_u\}$, $d_u=|H_u|$, $p_i=\sum_u X_{ui}$,
and $c_{uv}=|H_u\cap H_v|=(XX^\top)_{uv}$. All supports, means and norms are
computed from train. For explicit alternatives $T=O_u\cap O_v$ and $r_{ui}$ is the
observed rating.

| Similarity | Mathematical definition and assumptions | Advantages, disadvantages and fit to D04 |
|---|---|---|
| Co-count | $c_{uv}$ | Simple baseline. Prolific raters and popular movies create many coincidences. Favors highly active users. |
| Binary cosine (recommended) | $c_{uv}/\sqrt{d_ud_v}$ for $d_ud_v>0$. Norms cover the entire train catalog. | Normalizes history length, ignores joint absence and is naturally nonnegative. One common movie can yield 1 for singleton histories. Ignores rating magnitudes and popularity of the shared movie. Sparse integer product plus scalar arithmetic. |
| Rating cosine | $\sum_{i\in T}r_{ui}r_{vi}/\sqrt{\sum_{i\in O_u}r_{ui}^2\sum_{i\in O_v}r_{vi}^2}$ (missing entries zero-filled for the product). An overlap-only variant restricts both norms to $T$. | Captures rating magnitude, but ratings 1–5 are all positive, so agreement on disliked movies can produce a large positive weight. Overlap-only cosine can give 1 even for a single dissimilar-magnitude observation. Needs the explicit matrix. Observed interactions are more numerous than positives. |
| Pearson | For $\lvert T\rvert\ge2$, $\rho_{uv}=\frac{\sum_{i\in T}(r_{ui}-\bar r_{u,T})(r_{vi}-\bar r_{v,T})}{\sqrt{\sum_{i\in T}(r_{ui}-\bar r_{u,T})^2\sum_{i\in T}(r_{vi}-\bar r_{v,T})^2}}$. Means here are over the common observed set. A conventional CF variant uses each user's full observed train mean and overlap residuals. | Adjusts for additive rating-scale differences, supports negative correlations and can exploit explicit dislikes. Undefined for zero variance, unstable for small overlaps (two nonconstant ratings give ±1). More per-pair moments and mask handling, requiring a signed-neighbor/scoring policy. Pearson on co-positive ones is undefined. Pearson over zero-filled binary vectors measures association including absence, which has ambiguous meaning. |
| Jaccard | $c_{uv}/(d_u+d_v-c_{uv})$ when the union is nonempty. | Measures shared positives relative to the union, ignoring joint absence. Penalizes unequal history sizes more strongly than cosine because the union grows with unmatched positives. Same sparse co-count cost. Weak singleton pairs still need support regularization. Valid alternative if validation later justifies it. |
| Hard minimum support | Include only $c_{uv}\ge m$, $m\ge1$. | Simple reliable exclusion of low-support pairs. Abruptly discards evidence at the threshold and can isolate sparse users. |
| Significance weighting | Multiply similarity by $\min(1,c_{uv}/m)$, $m>0$. | Continuous up to the cap, with c≥m receiving full weight. Uses a thresholding scale from rating CF whose value remains to be investigated in D04. |
| Shrinkage (recommended) | Multiply by $c_{uv}/(c_{uv}+\lambda)$, $c_{uv}>0$, $\lambda\ge0$. | Monotonic support factor smoothly approaching 1, λ=0 restores cosine. Suppresses low-count coincidences while preserving weak evidence. May favor highly active or mainstream users. |

Neighborhood options include keeping all nonzero similarities (large storage and
score-time cost), similarity thresholds (variable degree and coverage), fixed
Top-K (bounded cost), or finding the nearest raters separately for each candidate
(potentially more support for difficult items, but candidate-dependent lookups and a
different model). Recommend a fixed Top-K **per query user** after shrinkage. The
unpruned similarity is symmetric. Pruning makes the retained graph directed, with
each retained neighbor contributing its complete positive history.

With $N_K(u)$ the retained positive-weight neighbors, the proposed score is
$s(u,i)=\sum_{v\in N_K(u)}w_{uv}X_{vi}$, with a score present only if some retained
neighbor likes $i$. Compare the following aggregation rules.

- Unweighted vote count $\sum_{v\in N_K(u)}X_{vi}$ treats all neighbors equally and
  loses their similarity differences. Weighted sum preserves both similarity and
  repeated votes.
- The conventional rating predictor divides a weighted rating sum by the sum of
  absolute similarities of the neighbors that rated the candidate (possibly using
  centered ratings and restoring the query-user mean). Restricting it to positive
  voters here gives $\sum w/\sum w=1$ for every supported item, eliminating ranking
  information. Using observed low ratings as zero votes with an item-specific
  denominator defines another model and makes exposure influence scores.
- Dividing by $\sum_{v\in N_K(u)}w_{uv}$, a fixed positive denominator for the query,
  yields a weighted positive fraction with the same within-user ordering in exact
  arithmetic. This could serve calibration if needed. Cross-user score calibration
  is outside D04 ranking. A raw sum is easier to reproduce and avoids a division.

## Audit TrainBundle — MovieLens 1M

Measured locally using `load_train_bundle` on `data/processed/ml1m/warm_topk_v1`,
with no calls to evaluation loaders and no validation or test labels read. The
loader verifies the manifest and train file checksums only (see
[prepared_io.py](../../src/movie_rec/data/prepared_io.py)). All figures below are
derived from the actual train arrays, with aggregates only reported. The provenance is recorded below.

- Dataset `ml1m`, `warm_topk_v1` global chronological 80/10/10 protocol, threshold 4.
- Source fingerprint `65a3b6bfaaa40ca59c0177ec66c1d8e57f19acfba0aa69615d74b496ce3ef187`.
- Processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`.
- Train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`.
- Schema `ml1m-prepared-v1`, preprocessing `d03-v1`, mapping `sorted-raw-id-v1`.
- Windows 11, Intel64 Family 6 Model 186 Stepping 2, Python 3.12.16,
  NumPy 2.5.5, SciPy 1.18.1, existing locked environment, CPU. The specified GPU
  is RTX 4050 (6 GB VRAM). The audit used sparse CPU products only.

| Quantity | Actual train measurement |
|---|---:|
| Train users × catalog items | 5,400 × 3,662 |
| Observed ratings | 800,168 |
| Positive interactions | 463,021 |
| Positive density $P/(UI)$ | 2.34147% |
| Mean positives/user (all train users) | 85.745 |
| Zero-positive users / items | 4 / 193 |
| Distinct unordered user pairs $U(U-1)/2$ | 14,577,300 |
| Pairs with $c>0$ (nonzero cosine before pruning) | 12,602,239 (86.4511%) |
| Zero-overlap pairs | 1,975,061 (13.5489%) |
| Directed off-diagonal nonzero entries | 25,204,478 |
| Mean co-positive count among nonzero pairs | 10.1847 |

The pair denominator includes zero-positive users and excludes all diagonal
entries. Cosine with positive norms and $c>0$ is positive. The same nonzero count
applies to finite positive shrink factors in mathematical arithmetic. All
quantiles below use linear interpolation, with zero-positive users included.

| Distribution | Min | P10 | Q1 | Median | Q3 | P90 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Positives/user | 0 | 16 | 26 | 54 | 110 | 199 | 262 | 447.01 | 1,209 |
| Co-positive count, all distinct pairs | 0 | 0 | 1 | 4 | 11 | 22 | 33 | 66 | 581 |
| Co-positive count, nonzero pairs only | 1 | 1 | 2 | 5 | 12 | 24 | 36 | 69 | 581 |
| Nonzero neighbor count/user before pruning | 0 | 3,669.8 | 4,371 | 4,914 | 5,211 | 5,318 | 5,348.05 | 5,378 | 5,394 |

| Positive interactions per user | Users |
|---|---:|
| 0 | 4 |
| 1–5 | 62 |
| 6–20 | 893 |
| 21–50 | 1,624 |
| 51–100 | 1,297 |
| 101–200 | 987 |
| ≥201 | 533 |

| Co-positive interactions per unordered pair | Pairs |
|---|---:|
| 0 | 1,975,061 |
| 1 | 1,891,477 |
| 2–5 | 4,522,128 |
| 6–10 | 2,532,967 |
| 11–20 | 2,020,729 |
| 21–50 | 1,341,865 |
| 51–100 | 256,426 |
| ≥101 | 36,647 |

| Number of possible neighbors per user | With $c\ge1$ | With $c\ge2$ |
|---|---:|---:|
| 0 | 4 | 11 |
| <20 | 4 | 13 |
| <50 | 4 | 14 |
| <100 | 5 | 18 |
| <200 | 5 | 25 |

About 15.0% of nonzero pairs have exactly one common positive and 50.9% have
at most five. Shrinkage λ=10 gives factors 1/11, 1/3 and 5/6 at counts 1, 5 and
50 respectively. Hard support 2 would remove seven additional positive-history
users' entire neighborhoods. These observations favor a soft default while
retaining potentially useful evidence for sparse users. They establish neither
the optimum λ nor ranking accuracy. Compared with M02's item-item overlap
51.61%, the user graph is much denser despite the same sparse $X$.

### Reproduction (aggregate profiling only)

Run from the repository root using `uv run --locked --extra pipeline python`
or the existing `.venv/Scripts/python.exe`. The block product uses integer counts,
discards the diagonal per row and keeps only a histogram and degree vectors.
No dense user-user matrix, raw user histories in output, or retained local profile
artifact is necessary. Manifest and train can also be placed in an isolated local
directory as in M02-D. The following is a replay of the audit calculation.

```python
from pathlib import Path
from time import perf_counter

import numpy as np
from movie_rec.data.prepared_io import load_train_bundle

start = perf_counter()
train = load_train_bundle(Path("data/processed/ml1m/warm_topk_v1"))
print("load seconds", perf_counter() - start)
print(train.metadata)
X = train.positive.astype(np.int32)
U, I = X.shape
d = np.diff(X.indptr).astype(np.int64)
p = np.bincount(X.indices, minlength=I)
assert np.array_equal(d, train.activity["user_positive_count"])
assert np.array_equal(p, train.popularity)
assert X.nnz == int((train.ratings.rating >= train.threshold).sum())
assert train.observed.nnz == len(train.ratings)
hist = np.zeros(I + 1, dtype=np.int64)
degree = np.zeros(U, dtype=np.int64)
degree2 = np.zeros(U, dtype=np.int64)
max_block_nnz = 0
start = perf_counter()
Xt = X.T.tocsr()
for lo in range(0, U, 256):
    hi = min(lo + 256, U)
    C = (X[lo:hi] @ Xt).tocsr()
    max_block_nnz = max(max_block_nnz, C.nnz)
    assert np.array_equal(
        np.asarray(C[np.arange(hi - lo), np.arange(lo, hi)]).ravel(), d[lo:hi]
    )
    for row in range(hi - lo):
        a, b = C.indptr[row:row + 2]
        co = C.data[a:b][C.indices[a:b] != lo + row]
        assert np.all(co > 0)
        hist += np.bincount(co, minlength=I + 1)
        degree[lo + row] = len(co)
        degree2[lo + row] = np.count_nonzero(co >= 2)
    del C
print("audit seconds", perf_counter() - start)
assert np.all(hist % 2 == 0)
hist //= 2
total = U * (U - 1) // 2
hist[0] = total - int(hist.sum())
assert hist @ np.arange(I + 1, dtype=np.int64) == (p * (p - 1) // 2).sum()

def histogram_quantile(h, q):
    rank = q * (int(h.sum()) - 1)
    a, b = int(np.floor(rank)), int(np.ceil(rank))
    i, j = np.searchsorted(np.cumsum(h), [a + 1, b + 1])
    return i + (j - i) * (rank - a)

qs = [0, .1, .25, .5, .75, .9, .95, .99, 1]
nonzero = hist.copy()
nonzero[0] = 0
observed_p = train.activity["item_observed_count"]
print(U, I, len(train.ratings), X.nnz, X.nnz / (U * I), d.mean(), (p == 0).sum())
print(total, hist[0], nonzero.sum(), nonzero.sum() / total)
print(nonzero @ np.arange(I + 1) / nonzero.sum())
for counts in (d, degree):
    print(np.quantile(counts, qs))
for h in (hist, nonzero):
    print([histogram_quantile(h, q) for q in qs])
print([int(((d >= a) & (d <= b)).sum()) for a, b in
       [(0, 0), (1, 5), (6, 20), (21, 50), (51, 100), (101, 200), (201, I)]])
print([int(hist[a:b + 1].sum()) for a, b in
       [(0, 0), (1, 1), (2, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, I)]])
print([(int((degree < k).sum()), int((degree2 < k).sum()))
       for k in (1, 20, 50, 100, 200)])
print(p @ p, observed_p @ observed_p, max_block_nnz)
print([(k, int(np.minimum(k, degree).sum())) for k in (20, 50, 100, 200)])
```

Cross-checks passed against rating threshold counts, D04 activity and popularity,
the diagonal of every product block, the even directed histogram, and the
independent identity $\sum_{u<v}c_{uv}=\sum_i p_i(p_i-1)/2$. One local run measured
0.257 s to load/verify and 0.816 s for the block product and histogram loop. These
are profiling elapsed times with no weight computation, neighbor sorting or
model scoring. M07-D will measure model runtime and peak memory separately.
Replaying the exact documented snippet reproduced all counts, distributions,
product work estimates, block nnz and pruned edge counts. The replay took 0.208 s
to load and 0.878 s for the profile calculation.

## Memory, complexity and hardware trade-offs

Use MiB = $2^{20}$ bytes. With 32-bit CSR indices and pointers, storage for a
matrix with E entries and U rows is $(b+4)E+4(U+1)$ bytes for b-byte weights.
Dense storage includes the diagonal positions. The full sparse estimate excludes
diagonal entries. All estimates exclude allocator/interpreter overhead, history,
temporary buffers and compressed checkpoint metadata.

| Representation | Entries/capacity | float32 MiB | float64 MiB |
|---|---:|---:|---:|
| Dense U×U | 29,160,000 | 111.237 | 222.473 |
| Full off-diagonal CSR | 25,204,478 | 192.316 | 288.463 |
| Top-20 CSR | 107,920 | 0.844 | 1.256 |
| Top-50 CSR | 269,800 | 2.079 | 3.108 |
| Top-100 CSR | 539,585 | 4.137 | 6.196 |
| Top-200 CSR | 1,079,085 | 8.253 | 12.370 |

The Top-K entry estimates are $\sum_u\min(K,n_u)$ with the measured $c>0$
degree $n_u$, positive representable weights and self excluded. They describe
planned storage for every K independent of which neighbors win. The float32
upper bounds $UK$ (including indptr) are 0.845, 2.081, 4.140 and 8.260 MiB
respectively. Positive uint8 CSR history requires about 2.23 MiB
($5P+4(U+1)$ bytes). The int32 copy for products is about 3.55 MiB plus its
transpose CSR (about 3.55 MiB), temporarily used during fit. Load/save will
bind to the supplied train history so the checkpoint need only contain $W$ and
metadata. Report raw CSR bytes and actual checkpoint file bytes independently.

- Computing $XX^\top$ by sparse multiplication traverses roughly
  $\sum_i p_i^2$ ordered co-count contributions, measured **257,162,343**,
  including self pairs. An explicit variant traverses approximately 542,397,750
  ordered observed co-rating contributions for one product. Pairwise correlation
  additionally requires moments and masks. Exact all-user sparse co-count work
  is governed by item posting lengths, especially popular movies.
- Full similarity construction has $O(U^2)$ worst-case storage and rank sorting
  cost $O(\sum_u n_u\log n_u)$, with 25.2M directed nonzero off-diagonal weights
  here. On-demand pairwise user intersections on sorted histories use
  $O(d_u+d_v)$ per pair and repeat work at scoring time. On-demand neighborhoods
  may make sense for a few isolated queries but are less useful for repeated
  scoring and reproducible benchmark artifacts.
- Construct $C_Q=X[Q,:]X^\top$ for contiguous blocks of B query users, compute
  weights and prune each row immediately. This uses the same co-count mathematics
  as the full matrix. Fit work is approximately $O(\sum_i p_i^2+\sum_u n_u\log n_u)$
  plus block overhead and sparse bookkeeping. The block maximum is $BU$ stored
  entries. Real B=256 audit had at most 1,228,040 stored entries (including
  diagonal) or 9.370 MiB as int32 CSR. Worst-case block payload is 10.548 MiB. The
  row-local weights/sort arrays and native sparse multiply workspace add memory.
  Retain one block at a time and allow $O(UK)$ for accumulated pruned results.
  Full sort is a straightforward deterministic baseline. Partial selection or
  blockwise heap merge can improve sorting only if the retained set is identical,
  including cutoff ties. Never pre-prune co-counts before shrinkage and cosine.
- For a request with C raw candidates, score by traversing neighbor positive
  rows and collecting requested movie scores. Work after mapping lookup is
  $O(C+\sum_{v\in N_K(u)}d_v)$ expected, with $O(C)$ additional memory. Sorted
  mapping lookup adds $O(C\log I)$ using binary search. At K=50 and the observed
  maximum history length 1,209, the traversal bound is 60,450 positive votes.
  Shared ranking adds sorting of supported and fallback candidates. Sparse
  row multiplication $W[u,:]X$ is an alternative, but eager $WX$ for every user
  could approach $UI$ entries and change floating accumulation order.

**CPU-first.** The primary profile demonstrates that blocked integer products are
viable using the already locked SciPy dependency on Windows/Python 3.12 and the
same interface on Linux CI. The RTX 4050 with 6 GB VRAM is unnecessary for the
initial design. GPU kernel/transfer overhead, sparse format conversion, additional
dependencies and reproducible tie semantics need measurement before a GPU path
could be justified. Current estimates describe matrix payloads. Peak RSS will be
measured in M07-D. ML-20M increases U substantially. Even bounded blocks do not remove
quadratic worst-case pair work or dense overlap. Before a 20M run, profile its
train supports, $\sum_i p_i^2$, index capacity, block workspace, fit time and
expected retained storage. A smaller B, exact streaming top-K over column blocks
or approximate candidate generation may be required. Approximation needs an
independently reviewed accuracy/recall trade-off.

## Provisionally approved architecture for M07-B (implementation pending TV1 approval)

Let $w^*_{uv}$ be the pre-pruning weight for two distinct positive-history users.

$$w^*_{uv}=\frac{c_{uv}}{\sqrt{d_ud_v}}\frac{c_{uv}}{c_{uv}+\lambda},\qquad u\ne v,\ c_{uv}>0.$$

For each query u, order available neighbors by decreasing $w^*_{uv}$ and ascending
raw user ID on mathematical ties. Retain the first K. Define $W_{uv}=w^*_{uv}$
for retained v (stored as float32) and structural zero elsewhere. Thus row u is
the list of users whose histories contribute to u. With $C_u$ the D04 raw
candidate set, the supported scores are $(WX)_{ui}$ for $i\in C_u$ with at least
one retained positive vote. All stored weights are strictly positive, so a key
is present exactly when evidence exists. Weights and results are finite.

| Provisionally approved pilot setting | Justification |
|---|---|
| `similarity=binary_cosine` | Directly matches positive relevance and D04 train representation with stable nonnegative similarity and simple sparse integer counts. |
| `aggregation=weighted_sum` | Rewards agreement by several similar users, preserves degree of evidence. Supported-only normalization degenerates. |
| `neighborhood_size=50` (K) | Bounded online work, approximately 269,800 retained edges across 5,400 users. All 5,396 positive-history users have ≥50 available neighbors. A proposed pilot default aligned with M02. |
| `shrinkage=10.0` (λ) | Median nonzero co-count 5, many low-support pairs. This provides a moderate penalty while retaining weak evidence. |
| Minimum support 1 (implicit) | Retain all positive co-counts before pruning. Measured support 2 may isolate more users. Avoid a separate parameter unless a future experiment justifies it. |
| `block_size=256` (B) | Measured block payload <10 MiB in the audit, similar to M02 convention. B affects resource use and must leave fitted state invariant. |
| Numeric precision | int32 co-count arithmetic with dimensional checks, int64 counts/pointers for sizing, Python integers for exact comparisons, float64 weight calculation/selection, float32 retained CSR and float64 accumulation. |

Use the same approved tuning budget as the other seven models under
[D04 evaluation](../06_evaluation.md). The proposed search plan has at most 12
deterministic trials, K ∈ {20, 50, 100, 200} and λ ∈ {0, 10, 50}. Keep
B, score semantics and binary metric fixed. Jaccard or support=2 could replace
pre-agreed grid trials in a separately authorized ablation if needed. Freeze
search plan before observing validation results, select by shared validation
NDCG@10 and record all trials. Test only after configuration and protocol lock.
The default settings above are engineering starting points.

### Fit and score pseudocode

```text
FIT(train):
    verify D04 metadata, mapping axes, canonical uint8 binary positive CSR
    snapshot mapping and X; compare row counts with train activity and item counts with popularity
    validate parameters, integer co-count bound and CSR index capacity
    Xsafe = X cast to int32 BEFORE multiplication; Xt = CSR transpose(Xsafe)
    for consecutive query-user block Q of at most B rows:
        C = Xsafe[Q, :] @ Xt
        for each row u in Q:
            keep entries (v, c) with v != u, c > 0 and d_u,d_v > 0
            compute weights in float64; select at most K by (-weight, raw_user_id)
            resolve numerical ambiguity at the K cutoff by exact squared-weight order
            store selected weights as positive float32, columns sorted by internal v
        release C
    publish fitted canonical CSR W (U,U) after all checks succeed

SCORE(raw_user, raw_candidates):
    require fitted state; validate integer raw IDs; map known candidates
    unknown query user or no retained neighbors or no candidates -> {}
    traverse retained v in canonical ascending user index order
        for each liked movie in X[v, :] in canonical item order:
            if movie is a requested known candidate, add weight in float64
    return supported raw candidate IDs and accumulated finite positive scores
```

Direct `score` operates on requested candidate IDs. The shared recommendation
wrapper supplies the eligible and unseen candidates, including exclusion of low
ratings and (for future test) validation observations. Duplicate candidate IDs
collapse into one key. Unknown integer IDs are omitted. Invalid types are rejected
before mapping. Never index the unknown sentinel -1. Unknown user, known zero-positive
user, isolated positive-history user, empty requested candidates and empty neighborhood
produce `{}`. A movie with positives in train but none in the retained neighbor
histories is unsupported, as is a movie with zero train positives. No local
popularity scoring or padding occurs in UserCF.

### Numerical ordering and precision (M02-C regression)

Co-counts are bounded by I, with observed maximum 581 off diagonal and 1,209
on the diagonal. A `uint8` sparse product would wrap when counts exceed 255.
Cast before multiplication, validate canonical binary values and guard int32
axis/nnz capacity. Convert d and c to float64 before products used in norms.
Reject invalid parameter types, nonpositive sizes, nonfinite/negative λ and
unrepresentable positive stored weights (extreme finite λ can underflow float32).

M02-C showed that mathematically equal cosine weights can differ by one float64
ULP and select the wrong neighbor. Reuse its numerical tie-resolution approach
([implementation](../../src/movie_rec/models/itemcf.py),
[reference tests](../../tests/unit/test_itemcf_reference.py)) with user axes.
An ordinary float64 lexicographic order is the fast path. When weights around the
K boundary differ within a conservative relative window of eight float64 epsilons,
collect the whole boundary group and order them exactly, including smaller raw ID
only for exact equality. For λ represented by the exact ratio a/b of the accepted
finite binary float, order positive weights in a fixed u row by the rational

$$q(v)=\frac{c_{uv}^{4}}{d_v(c_{uv}b+a)^2}.$$

This is $w^{*2}_{uv}$ with positive constant $b^2/d_u$ removed. Python integers
and `Fraction` allow overflow-free exact comparison without a square root. The
window flags ambiguity for exact comparison, which keeps near-but-distinct weights
ordered numerically. Implement and independently test the window across supported
inputs, including extreme finite λ, and reject nonrepresentable weights. Selection
occurs before float32 quantization. Store canonical CSR columns in increasing user
index order (raw IDs sorted by D04). At inference sum in that fixed order using
float64, return the actual numeric scores, and let D04 apply descending score and
ascending raw **item** ID at exact numeric ties. Quantization may make close
mathematical scores equal. Verify both exact pruning membership and post-quantization score/rank
against an independent oracle. Cross-platform floating tolerances must be stated.

### Hand-computed example and real toy audit

Raw user IDs 10, 20, 30, 40, 50, 60. Raw movie IDs A=10, B=20, C=30, D=40,
E=50, F=60. User 10 also rated E=2, and user 60 rated F=2. All displayed ones
have rating ≥4 and other zeros have no ratings except those two low ratings.

```text
       A B C D E F            co-counts XX^T (users in raw ID order)
10     1 1 0 0 0 0          2 2 1 1 0 0
20     1 1 1 1 0 0          2 4 2 2 0 0
30     1 0 1 0 0 0          1 2 2 0 0 0
40     0 1 0 1 1 0          1 2 0 3 1 0
50     0 0 0 0 1 0          0 0 0 1 1 0
60     0 0 0 0 0 0          0 0 0 0 0 0
```

For K=2, λ=1, $w_{10,20}=\sqrt{2}/3\approx0.47140452$,
$w_{10,30}=1/4$, $w_{10,40}=1/(2\sqrt{6})\approx0.20412415$ before pruning.
Retain users 20 and 30. Candidate C receives both votes, $s(10,C)\approx0.72140452$.
D receives only the vote of user 20, $s(10,D)\approx0.47140452$. E is seen and F
has no evidence. D04 candidates are C,D,F, so a request of length 3 returns
`(30,40,60)` with F as fallback, even though its popularity is zero. A request of
length 5 returns the same three movies. With K=3, E has neighbor evidence but is
still removed by D04 before calling score. User 40 retains users 20 and 50, while
user 20 retains users 10 and 30, so $W_{40,20}>0$ and $W_{20,40}=0$. This provides
a regression for accidentally traversing the transpose. User 60 has empty scores
and is outside the warm eligible cohort.

The small matrix was multiplied locally using dense NumPy and the weights cast
to float32, with float64 score computation. Verified the user 10 scores above,
asymmetric retention and a different row 40 score under $W^\top X$. On a second
synthetic 2×300 binary matrix, SciPy `uint8` multiply produced 44 instead of 300,
and int32 multiply produced the correct 300. Checked exact squared equality for
λ=0, query $d_u=3$, users of lengths 9 and 1 and overlaps 3 and 1 respectively,
both with weight $1/\sqrt{3}$. The smaller raw neighbor ID must win with K=1.
These are mathematical checks of the proposal. Adapter and full D04 behavior will
be verified by unit/integration tests in M07-B/C.

## D04 interface and compatibility assessment

Cross-checked [shared contract](../15_shared_data_contract.md),
[contracts.py](../../src/movie_rec/contracts.py),
[POP](../../src/movie_rec/models/pop.py), [ItemCF](../../src/movie_rec/models/itemcf.py),
[recommendation.py](../../src/movie_rec/evaluation/recommendation.py), and
[ranking.py](../../src/movie_rec/evaluation/ranking.py). D04 already supports
this adapter without changes to the shared schema, split or metrics.

| D04 requirement | Proposed UserCF compliance |
|---|---|
| Train-only fit | `fit(train: TrainBundle) -> None` uses `positive`, train mappings, activity and bundle metadata only. Snapshot state and verify shape/count alignment and reject invalid bundle. Never read raw dataset paths or evaluation files in model code. |
| Raw/internal IDs | Sorted `int64` raw axes, user indices 0..U−1, item indices 0..I−1. CSR matrix orientation is query-user rows × neighbor-user columns. `score(user_id: int, candidate_ids: Sequence[int]) -> Mapping[int,float]` returns raw movie ID keys only. |
| Shared candidates / seen exclusion | Use D04 `evaluation.candidate_ids` via `recommend_with_fallback`. Validation candidates exclude all observed train ratings. Future authorized test candidates exclude all train + validation observations. Catalog is all items rated in train, including zero-positive. No fit or refit on held-out partitions. |
| Unsupported / cold entities | `ModelCapabilities(supports_zero_positive_items=False)` and omit unsupported entries, including known zero-positive items and items unreachable by retained neighbors. Unknown/zero-positive users directly yield `{}`. Wrapper rejects unknown or ineligible users before scoring. Cold-start ranking belongs to a separate protocol. A warm eligible positive-history user with no neighbors gets shared fallback. |
| Fallback | D04 ranks supported scores first and fills remaining slots with unscored eligible candidates by train positive popularity decreasing/raw item ID increasing. It may include zero-count items. Invalid score/type, non-finite or noncandidate keys fail contract. Coverage and fallback are computed by `summarize_fallback` with D04 denominators. |
| Determinism | Exact weight cutoff rule above for user IDs. Use shared `rank_candidates` for returned scores/item ID ties. No stochastic seed needed. Tests compare candidates in permuted order, block sizes, repeat fits and checkpoint replay. |
| Checkpoint/load | `save(directory: Path) -> None`, `load(directory: Path, train: TrainBundle) -> Self`, metadata as below, `model_id=usercf` and own model version. Load validates full identity before matrix state. |
| Evaluation | Use common full ranking, warm eligible cohort (≥1 train positive and relevant eligible item), binary relevance, macro Precision/Recall/NDCG@5/10/20, primary NDCG@10. Audit exclusion counts, cold cases, novelty/coverage, fallback, resource cost and same-candidate comparison to M01/M02. E01 owns evaluator/metric integration for later phases. |

**Reuse and independence.** M02 demonstrates validation of canonical positive
CSR, dimension/parameter guards, deterministic cutoff correction, fitted state,
SHA-256 and JSON/NPZ checkpoint structure, direct candidate mapping, and dense
oracle tests. Reuse public `ModelArtifactMetadata`, `ModelCapabilities`,
`IndexMappings`, `array_fingerprint`, `canonical_hash`, `sha256` and shared
evaluation functions. Follow M02 patterns with user axes and independent
UserCF code using the public contract boundaries. Keep M01/M02 production code and their tests intact.

**Proposed checkpoint v1.** New/empty directory with `model_metadata.json`
(D04 `ModelArtifactMetadata.from_train`), `similarity.npz` containing CSR
`data` float32, `indices`/`indptr` int32, `shape` int64 `(U,U)`, and
`parameters.json` with format version `1`, orientation `query-user-row`, K, λ,
B, input fingerprint binding both raw mapping axes and positive CSR pattern,
matrix/metadata SHA-256 and canonical manifest fingerprint. Use compressed NPZ
without pickle. Recover train history from a verified supplied TrainBundle.
Follow M02's staging/exclusive creation and manifest-last completion convention.
Failed writes require a fresh directory to preserve completed artifacts,
and incomplete artifacts must fail load. First call
`ModelArtifactMetadata.load_for_train` to validate model identity/version and
all dataset, protocol, schema, mapping and split fingerprints. Validate hashes,
manifest/parameter types, data shape, dtypes, index bounds, row pointers,
sorted unique columns, per-row degree ≤K, zero diagonal, positive finite weights
≤1, and no edges incident on zero-positive users. Bind actual input fingerprint
to prevent same-shape mismatches. Reject missing/corrupt files, symlinks and
incompatible metadata with explicit errors. Model version starts at `1`
and changes when fit/scoring semantics or incompatible format change.

### Approved scope and benchmark integration (M07-A.2)

The [roadmap](../08_roles_and_roadmap.md) preserves M03 FP-Growth (TV2) and adds
M07 UserCF (TV1). The [planned benchmark configuration](../../configs/experiments/ml1m_benchmark.json)
now lists eight model IDs, including `usercf` under D014. The original seven
IDs and relative order are preserved. The benchmark list has status `planned`
and includes scaffold-only methods, with actual availability independently
controlled by the E01 runtime registry.

At the M07-A.2 fetch, E01 remained unmerged and unchanged at
`be13a3f1feb54a009cfebb0ee5601d5bb2209fe7`. Its `src/movie_rec/experiments/runner.py`
lines 22 and 25–33 register only POP and require both planned membership and an
implemented `MODELS` entry. The model config is read only after these guards
(lines 63–65). The E01 CLI derives choices from `MODELS` (line 14 of
`src/movie_rec/evaluation/__main__.py`). This allows `usercf` to be listed now
without making an unavailable adapter executable. No new runtime registry or
model config is added in M07-A.2. M07-B will create the adapter and model config.
M07-D/E must coordinate with TV2 to add the implemented adapter and version to
the accepted E01 registry, and verify config, artifacts, evaluator, CLI and
freeze/test gates before X01. The unmerged E01 branch was inspected read-only.

Benchmark fairness follows the same MovieLens 1M `warm_topk_v1` temporal
split, train-only fit, warm eligible users, candidate catalog, exclusion of all
prior rated items, tie-breaks, D04 fallback, Precision/Recall/NDCG@5/10/20,
primary NDCG@10, novelty, coverage and resource reporting as the other seven
models. Tune on validation under the same approved trial budget. Reserve the test
partition for frozen final evaluation. [Evaluation protocol](../06_evaluation.md)

## Risks, edge cases and limitations

- Exposure and mainstream titles influence co-counts, even with cosine. Heavy
  neighbor histories can generate many positive votes. Shrinkage may increase
  mainstream bias. Evaluate novelty, coverage, activity cohorts, user-level
  fallback and score coverage alongside NDCG after evaluator authorization.
- Sparse histories, empty neighborhoods and tail movies can have limited support.
  Pruning can remove an item's only contributing neighbor. Preserve unsupported
  semantics, and separate fallback diagnostics from model predictions.
- User and item axes include isolates. Empty-positive train matrices within valid
  D04 axes should produce an empty neighborhood CSR and empty score mappings. Reject input structures outside D04 (empty training partition, invalid axes,
  noncanonical CSR, count inconsistencies). Handle K larger than available
  neighbors or U−1, B larger than U, zero λ, invalid λ/K/B, unknown IDs,
  duplicate/empty candidates, fit failure, repeated fit and unfitted access.
- Float32 quantization, numerical ties, int32 overflow, large λ underflow,
  row/column transposition and corrupt checkpoints are specific correctness risks.
  Fixed traversal and storage order help reproducibility across platforms, and
  independent reference comparisons establish behavior rather than relying
  on observed ML-1M output alone.
- All-user overlap is 86.45%. Memory is bounded by blocks and Top-K while fit
  computation remains quadratic in the worst case. Reprocessing the model for
  new users or a new train cutoff requires a new compatible fit. A 20M scalability
  extension needs its own engineering and benchmarking approval.

## Implementation roadmap and acceptance gates

Each phase records commit/config/versions, evidence, deviations and the
independent reviewer. TV1 approves before moving forward. All synthetic held-out
examples are invented fixtures used for correctness tests only. Real validation
and test labels stay outside this design phase.

### M07-B — implementation and unit tests

- Implement separate `src/movie_rec/models/usercf.py`, provisionally approved
  config defaults in `configs/models/usercf.json`, and tests after TV1 explicitly
  authorizes M07-B. Follow the numeric policy and proposed checkpoint schema.
  No new dependencies.
- Expose compatible fit/score/save/load/capabilities and inspectable CSR copy. Fit consumes a verified TrainBundle, publishes fitted state only on success,
  has shape U×U, preserves input and uses at most B query rows per product.
- Unit tests must reproduce the golden co-counts, shrunk weights, fixed query
  Top-K and asymmetric scoring, hand-computed scores and support keys. Include
  λ=0, user/item count mismatch, noncontiguous raw IDs, raw user-ID cutoff ties,
  near-distinct weights, float64 accumulation and item-ID score ties, duplicates,
  empty/unknown candidates, unknown/zero-positive/isolated users, all-zero
  positive data, missing evidence, zero-positive items and invalid inputs.
- Verify uint8 overflow regression on ≥256 common movies, K=1 and K>U−1,
  B=1/non-divisor/>U, no diagonal, positive bounded weights, canonical storage,
  stable repeated/blockwise fit, and a bounded sparse product with no dense U×U
  allocation or eager user-item prediction matrix. Verify failed fit/save does not publish partial
  usable state, load roundtrip with equivalent score keys/values/ranking, wrong
  model/version, mapping/fingerprint mismatch, tampered arrays and manifest,
  invalid CSR pointers/dtype/duplicates, incomplete or existing artifacts.
- Test wrapper with synthetic partitions (including train-observed low ratings and
  validation-seen test candidates) against the exact D04 recommendation/fallback
  order. Two bundles with identical train and differing synthetic held-out labels
  must have identical fitted W and scores. Run full pytest, Ruff and lock check.

### M07-C — independent correctness audit

- Independent reviewer derives the user-level formula and orientation, implements
  a small **independent** dense or exact-rational oracle for neighbor membership
  (no model helper reuse), and scores with quantized weights in canonical order.
  Verify exact supports/ranks/keys, raw IDs and near-boundary ties, plus numeric
  score agreement (e.g. absolute tolerance 1e−6 on golden weights versus real
  mathematics and exact/near-machine precision against the quantized oracle).
- Randomized small valid fixtures with isolates, low ratings and varied K/λ/B
  compare every row and candidate score to the oracle. Include transposition
  traps, the M02-C mathematical tie defect with $d_u=3$ and $d_v=9,1$, deliberately
  distinct nearly equal shrunk weights on both sides of cutoff, and malformed
  checkpoint variants with recomputed checksums to exercise structural validators.
- Test true independence from synthetic held-out labels and enforce sparse
  product block sizes with instrumentation. Run wrapper on both synthetic
  partitions, check diagnostics denominators and fallback. Record findings by
  severity, corrections and regression results. All critical/high findings resolved
  and no unresolved contract violation. TV1 reviews math and test evidence.

### M07-D — performance, checkpoint and integration validation

- Use only primary ML-1M manifest and train files in a physically isolated copy
  (no evaluation directory), matching fingerprints above. Run default and B
  comparisons (e.g. 128/256/512), and representative K sizes. Compare canonical
  W hash across B. Measure fit including product and selection, load/save,
  raw CSR bytes, checkpoint bytes, process peak RSS including native buffers,
  CPU/thread settings, versions, and scoring/wrapper median and p95 on fixed
  sampled train users and synthetic evaluation candidates derived solely from
  train. Separate bundle loading from fit, warmup from repeated timings. Report
  repeat counts and candidate sizes. Do not infer exact RSS from payload estimates.
- Baseline memory acceptance for default K=50 is 269,800 edges under this exact
  fingerprint, ≤2.081 MiB raw CSR, product blocks ≤256 query rows, no full Gram or
  prediction matrix. Propose three process-isolated runs at defaults. All must complete
  without OOM and agree in fitted-state hash, supported keys/scores and ranking
  before/after load. Report observed end-to-end time/RSS and compare with M02/M01
  on same machine and input. Investigate unexpected growth, set practical runtime
  budget with TV1 once measured. Do not declare a speed target from audit timing.
- Run a deterministic D04 integration smoke on synthetic eligible users with
  candidate sets derived from actual train observed history, including forced
  fallback, no duplicate/seen items, exact supported-first ordering, coverage
  and equivalent restored-model recommendations. Synthetic held-out fixture
  tests cover eligibility and test-prior masking. If authorized later, a real
  validation smoke can use the D04 evaluator. Ranking-quality selection and
  official benchmarks remain E01/X01 tasks. No real test labels before lock.
- Verify Windows CPU with Python 3.12 and Linux CI compatibility using the
  existing test/lock workflow. Check checkpoint portability on both platforms.
  Any numerical divergence in weights/rank receives an explicit analysis.
  ML-20M and GPU implementation are outside this gate.
- After E01 is accepted and M07-C correctness review passes, coordinate with TV2
  on registering `usercf` in the E01 runtime `MODELS` registry. Verify that the
  planned benchmark ID, model JSON, adapter version, CLI and checkpoint evidence
  agree. Exercise registration, ranking and freeze guards on synthetic fixtures.
  Complete the registration in M07-E if E01 acceptance is still pending at M07-D.

### M07-E — release readiness and handover

- TV1 accepts M07-B/C/D evidence. Replay one default CPU smoke from a clean
  checkout with verified train fingerprints and locked dependencies. Record
  code SHA, model version, model state/checkpoint hash, output hash, timing,
  test/lint and lock results. Compare across repeated fits and checkpoint reload.
- Extend this method note with actual implementation configuration, independent
  audit findings, confirmed checkpoint format and measured resource evidence.
  Explain the D04 adapter entry points, train-only reproduction, unsupported
  policy and prerequisites for TV2 evaluator integration. Keep artifacts/dataset
  ignored and record only measured results.
- Confirm executable E01 registration and the approved eight-model benchmark
  membership, and obtain human approval of the common validation search plan
  before X01. Record integration evidence and any remaining E01 dependency.
  Run clean-diff checks, applicable local and Linux CI gates, record remaining
  limitations and reviewer signoffs. PR and any release/merge require explicit PM
  authorization under repository rules.

## Historical M03-A verification and decision

- Repository preflight passed. Relevant source, test, config and contract
  files were inspected for the design.
- Actual train bundle audit and independent aggregate/count checks passed.
  Tiny mathematical examples were executed on CPU. Real validation and test
  partitions were never loaded. No datasets or generated profile artifacts added.
- Full existing pytest suite passed (184 tests, 8.75 s). A first run used a
  nonexistent temporary parent and failed during fixture setup. The rerun with a
  freshly created temp parent passed without test modifications. `ruff check .`
  passed and `uv lock --check --offline` passed using the existing local uv cache.
  Checks exercise the existing M01/M02/D04 code, with UserCF tests deferred to B.
- Final diff inspection confirmed the sole new file `docs/methods/usercf.md`.
  Whitespace, code fence balance, table structure and local link targets passed
  checks. The document's train-only reproduction snippet ran successfully.
- AI assistance for M03-A includes source synthesis, train-only aggregate audit,
  alternative analysis, numeric toy checks, contract review and proposed design/
  acceptance criteria. At M03-A handover, human verification and design approval
  were pending. Its conditional GO recommendation applied to the subsequent
  implementation phase, originally assigned provisional M03 numbering.

## M07-A.2 reconciliation and decision

TV1 subsequently accepted M03-A research and M03-A.1 audit and provisionally
approved the design and pilot defaults. D014 approves the task ID, owner, model
ID and eight-method benchmark scope. The local branch was renamed from the
historical `feat/m03-usercf` to `feat/m07-usercf` without changing the base commit
`e235b20729439e0fff1be86a4c36388aae48edf1`. The untracked research note's SHA-256
before and immediately after the rename matched
`9f05302181d633c92a74bf3ebcf935dbf0b82ae84ea72104e1ce2bc21bb37b71`.

AI assistance in M07-A.2 reconciled documentation, planning membership and
roadmap dependencies with TV1's approved decisions, and checked the E01 registry
boundary. No new research or data profiling was necessary. No real validation or
test labels were opened. The numerical and algorithmic design, historical
measurements, and D04 shared data contracts are unchanged.

**M07-A.2 verification** — the existing full pytest suite passed (184 tests,
13.79 s on the updated benchmark list). Ruff, `uv pip check` (61 compatible
installed packages) and `uv lock --check --offline` passed. Git diff and
documentation checks confirmed eight unique planned IDs with the original seven
in order, all M01–M06 task assignments and D001–D013 decision rows preserved,
future M07-B/C/D/E references, historical fingerprint/count evidence, E01's
adapter-availability guard, valid Markdown tables/code fences/local links, and
changes restricted to seven documentation files and the planned benchmark JSON.
TV1 review of this reconciliation is pending.

**GO for M07-B, subject to explicit TV1 authorization.** The scope and roadmap
conflicts are resolved. Implementation, ranking-quality gains, optimal
hyperparameters, checkpoint implementation, measured fit/score runtime and peak
memory, Linux execution, executable E01 registration and ML-20M scalability
remain pending. E01 integration is a later-phase dependency. Stop at M07-A.2
until TV1 explicitly approves M07-B.


## M07-B — implementation and validation (TV1 authorized)

Branch `feat/m07-usercf`, base `e235b20729439e0fff1be86a4c36388aae48edf1`
(merge PR #4). Local main and origin/main matched at preflight. A read-only live
`git ls-remote` check confirmed that main and E01 still point to that base and
`be13a3f1feb54a009cfebb0ee5601d5bb2209fe7` respectively. The eight-model D014
planning changes and the M07-A.2 historical design are preserved.

### Implemented adapter

`src/movie_rec/models/usercf.py` exposes `UserCF`, with model ID `usercf` and D04
string model version `"1"`. The config follows the M01/M02 JSON convention. TV1's
M07-B assignment explicitly requests a configurable minimum co-positive support,
so `min_support=1` is now an explicit parameter alongside `neighborhood_size=50`,
`shrinkage=10` and `block_size=256`. Positive integer parameters and finite
nonnegative shrinkage are validated. A minimum support above the possible
intersection size is valid and yields empty neighborhoods. These are pilot defaults.

The adapter uses the binary cosine model and co-positive shrinkage specified above
(informed by Breese et al., Herlocker et al. and Nikolakopoulos et al.). For each
query user it counts shared liked movies using blocked int32 CSR products, scales
the intersection by the geometric mean of both positive-history lengths, and
multiplies by the support-dependent shrinkage factor. It selects K neighbors from
eligible distinct users and accumulates similarity-weighted binary votes for
requested known items. The weights and selection are float64. Exact rational
squared-weight comparisons within the M02 cutoff ambiguity window establish the
mathematical ordering, with ascending raw user ID resolving equality. Float32
quantization happens after pruning. Positive subnormals are supported, and an
unrepresentable retained weight raises a contract error. Stored canonical CSR
columns fix the float64 accumulation order. The shared D04 wrapper handles the
all-prior-seen exclusion, unsupported evidence, popularity fallback, and final
raw item-ID ranking. Direct scoring accepts the caller's raw candidate set.

Training validates D04 identity and axis structure, canonical binary history,
int32 axis/entry capacity, and both user and item positive-count alignment. It
snapshots mapping and history and publishes fitted state only after success.
Co-counts cannot exceed the item-axis size, so the int32 accumulation is safe
under the dimension guard. With P positives, U users, item supports p_i, and
n_u valid neighbors before pruning, the approximate fit work is
$O(\sum_i p_i^2 + \sum_u n_u\log n_u)$ plus sparse bookkeeping and exact cutoff
comparisons. The fit holds the positive history, int32 product inputs and one
sparse block of at most B query rows, with row-local temporary arrays and
$O(UK)$ retained output. It never allocates a dense all-user Gram or eagerly
computes all user-item predictions. Request work after ID mapping is proportional
to the candidate count plus the sum of the retained neighbors' history lengths.
Full peak RSS and scalability remain M07-D work.

Checkpoint v1 uses compressed CSR NPZ plus D04 metadata and parameters JSON,
including `min_support`, actual train mapping/history fingerprint, orientation,
format version and checksums. It verifies metadata compatibility before archive
state and validates canonical CSR structure, dtype, bounds, positive finite
weights, diagonal, degree and support-capable endpoints. It restores the verified
train history and publishes the manifest last on save. New/empty directory and
exclusive file creation follow M02. Exhaustive semantic corruption and resource
review remain scheduled for subsequent authorized phases.

### Tests and technical evidence

- Baseline suite before edits: 184 passed. M07-B tests were written before or
  alongside configuration, fit, scoring/D04 and checkpoint increments.
- UserCF-specific tests: 91 passed (50 unit/contract/checkpoint cases, 41 reference
  cases), 3.10 s. The independent oracle intersects positive sets and sorts all
  candidates using exact squared rational similarities, then compares small dense
  weighted scores and ranks. Eight deterministic seeds × four configurations,
  each tested across block sizes and a repeated block setting, plus degenerate
  fixtures and explicit lambda=0 and nextafter(2.0) cutoff regressions. Membership
  and raw-ID keys/ranks match exactly, weights agree with the mathematical oracle
  at relative tolerance 6e-8 and the expected float32 matrices exactly on this
  environment. Float64 scores agree with quantized reference at relative
  tolerance 1e-14. The sparse instrumentation verifies int32 block products and
  prevents dense CSR conversion in a synthetic fit.
- Hand example, support and self exclusion, asymmetric query-row pruning,
  >255 shared movies, zero-positive entities, failed/repeated fit, invalid
  parameters/input, subnormal/underflow storage, unknown/duplicate/empty candidates,
  synthetic validation/test prior filtering, fallback and ranking, checkpoint
  roundtrip and structural corruption tests pass. Synthetic held-out changes
  leave train-derived neighborhoods and scores identical.
- Full pytest: 275 passed in 19.05 s. Coverage.py 7.18.0 from the existing local
  M02-C temporary tooling (no dependency or lockfile additions) also ran the full
  275-test suite in 30.39 s. UserCF statements 231/239 (96.65%), branches 70/76
  (92.11%), combined 95.56%. Uncovered guards include invalid axis reconstruction,
  impossible positive similarity arithmetic, int32 retained-capacity overflow,
  publication race, symlink artifact and unexpected manifest/archive structure.
  No lines excluded. Full Ruff, `uv --no-cache pip check` (61 compatible packages),
  `uv --no-cache lock --check --offline` and Git whitespace checks passed.

### Bounded ML-1M smoke (actual measurements)

One default CPU fit on Windows 11, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1.
The D04 loader received a temporary copy containing only the original manifest
and the eight train files. The exact processed/train-split fingerprints match
the historical audit above. After fitting, 32 train-derived warm queries were
selected with RNG seed 42; four requests were used for warmup. A synthetic
EvaluationPartition used only train observations, empty ratings/relevance and
the sampled user indices. `recommend_with_fallback` at request K=20 was timed
including candidate construction, scoring, ranking and fallback. Recommendation
uniqueness, seen exclusion, model order and score equality for reversed candidate
order were checked. No real validation or test labels were accessed.

| Quantity | Measured result |
|---|---:|
| Train users | 5,400 |
| Train items | 3,662 |
| Positive interactions | 463,021 |
| Neighborhood shape | 5,400 × 5,400 |
| Retained directed neighbors | 269,800 |
| Max neighbors/user | 50 |
| Empty neighborhood rows | 4 |
| Raw CSR payload | 2,180,004 bytes (2.079 MiB) |
| Fit wall clock | 3.194 s |
| Recommendation median latency | 5.366 ms |
| Recommendation p95 latency | 6.956 ms |

The measured edge count and CSR payload agree with the earlier theoretical
estimates at K=50. The run completed without observed resource failure; peak
process memory and repeated-process timing were not measured in this bounded
smoke. Measurements describe engineering feasibility only. The temporary
train-only copy was removed on completion.

### Handover

AI assistance covered the original design's Python implementation, test cases,
local smoke and report. TV1 human verification of the math, tests, measurement
provenance and code remains pending. No data-contract changes, production M01/M02
changes, new dependencies, ranking-quality metrics, hyperparameter tuning or
runtime registry changes were required. E01 currently registers POP only;
TV2 coordination and accepted registry/config/CLI/evaluator/checkpoint and
freeze-gate integration are dependencies for M07-D/E. Linux CI execution,
large-scale capacity/race stress, full checkpoint compatibility and performance
audits, and ML-20M scalability remain unverified.

**GO recommendation for M07-C**, pending explicit TV1 authorization of the
independent correctness audit. **M07-B — Ready for M07-C.**

## M07-C — independent correctness and numerical audit

### Baseline and scope

TV1 authorized this branch-local audit on 2026-12-21. HEAD on `feat/m07-usercf`
and live main both resolved to `e235b20729439e0fff1be86a4c36388aae48edf1`.
Live E01 remained separate at `be13a3f1feb54a009cfebb0ee5601d5bb2209fe7`.
Its experiments runner registers POP only. At entry seven tracked planning files
were modified and five M07 files were untracked. To reproduce the baseline one
needs the M07-B working copy as well as the commit. Its usercf.py SHA-256 was
`ff319f81ac08f08d0761fd91d05ab5b3d600fe8201e6f16e5731a03984855520`.
Before edits, full pytest passed 275 cases in 11.64 s and both UserCF modules
passed 91 in 2.35 s. Both runs reported an unwritable optional pytest cache.
Final runs used `-p no:cacheprovider`.

### Mathematical and numerical verification

Each binary row records the set of train movies rated at least four. A dot product
counts the intersection c, and the row norm is the square root of the set size d.
Cosine therefore contributes c/√(dᵤdᵥ). Multiplying by c/(c+λ) discounts small
intersections. Removing self and pairs below minimum support before truncation
gives a directed neighborhood. Each retained user votes once for every candidate
in their positive set with the stored weight. A zero-positive row has no votes.
This applies the neighborhood and significance-weighting ideas reviewed by
Nikolakopoulos et al. to binary train evidence. [Paper](https://arxiv.org/abs/2109.04584)

For the configured binary64 λ=p/q and a fixed nonempty source, squaring the
positive weight gives c⁴q²/[dᵤdᵥ(cq+p)²]. Cancelling q²/dᵤ proves the comparator
key in the adapter. Python integers keep the exact products. D04 sorted unique
raw IDs make column order the correct secondary key. Within the int32 bounds
degrees and intersections convert exactly to binary64. The product of degrees,
square root, offset addition, divisions and final multiplication incur a few
roundings. For normal positive results their accumulated relative error per
weight is below 6 binary64 unit roundoffs under round-to-nearest (the square
root halves the first product's relative error); the 8-epsilon
cutoff window allows for errors on both sides. Binary64 subnormal weights are
far below positive float32 storage. Underflow of a retained weight raises.
The float64-to-float32 cast occurs after selection. Scores sum the stored values
in ascending neighbor index using binary64. Quantization may tie two candidate
scores even when their real-valued counterparts differ.

The B oracle independently intersected sets but formed a dense matrix that lost
neighbor order and used the shared ranking helper on the actual result. The C
oracle starts from raw fixture ratings, evaluates the unsquared formula with
400 significant decimal digits, and checks every neighborhood prefix by fitting
successive K values. It predicts votes and both partitions' final item order
without model scoring, selection or ranking helpers. Degrees 25 and 144 with
overlaps 1 and 2 tie at λ=0.5. The adjacent binary64 values distinguish selection
even where the stored weights coincide. A disposable in-memory variant disabling
the exact correction failed at 0.5. Cases include zero, minimum positive binary64,
non-dyadic decimal input, float32 subnormal storage, maximum finite shrinkage,
over-axis parameters, block sizes 1/3/>U and a zero-positive row and column.
The B reference suite additionally compares eight seeded random graphs across
four parameter sets and repeated block settings.

Canonical binary CSR makes every co-count ≤ item count ≤ INT32_MAX; both count
operands are promoted before multiplication. Degree normalization multiplies in
binary64. CSR position totals accumulate in int64 and are checked before casting.
Explicit zeros, duplicate and unsorted indices violate the D04 input guarantee
and are rejected. Empty rows/columns and a partial last block are valid.
With P positives and E retained edges, fit needs history, two int32 sparse
operands, row scratch, retained pieces and a second O(E) concatenation buffer.
A product can have min(B,U)×U entries, including a full sparse Gram for B≥U.
No persistent unpruned Gram or dense prediction matrix is required. For n
eligible targets the float sort costs O(n log n); an ambiguity window of m
adds O(m log m) exact comparisons and O(m) temporary keys. A large exact tie
can make m=n. Fraction arithmetic cost depends on the bit lengths of the
binary64 ratio and counts. The default smoke completed; peak RSS and worst-case
tie throughput remain M07-D measurements.

### Findings and regression evidence

Locations below refer to the final adapter and dedicated audit tests. No Critical
finding. The independent standards review also noted that M02 and M07 duplicate
cutoff logic. Future numerical changes should be checked against both oracles.

| Severity | Location and counterexample | Expected, observed, impact and remediation |
|---|---|---|
| High, fixed | usercf.py:334, test_usercf_audit.py `test_inconsistent_checkpoint`, `test_checkpoint_constraints` | Two users like {11} and {11,22}. A checkpoint with λ=10 weights and internally consistent λ=0 manifest restored a vote of 0.0642824322 instead of rejecting it (λ=0 fit gives 0.7071067691). Structural checks also allowed an edge between disjoint positive histories. Load now counts the actual intersections for retained endpoints, checks minimum support and compares the declared formula at storage precision. |
| Low, fixed | usercf.py:320, `test_mapping_checked_before_npz` | Shifting raw user IDs by 1 while keeping the supplied metadata identical caused archive decompression before fingerprint rejection. The loader now rejects the input before opening NPZ. The regression traps any archive open. |
| Low, fixed | usercf.py:114, `test_parameter_boundaries` | Fraction(-1,10¹⁰⁰⁰) rounded to negative zero before sign validation and fitted an unintended unshrunk model. Check the original sign. |
| Low, fixed | usercf.py:104, `test_parameter_boundaries` | With Python's default 4300-digit limit, 10⁴³⁰⁰ as K, B or support fitted but could not be saved in v1 JSON. Construction now reports the serialization limit immediately. Over-axis values such as 2⁸⁰ remain usable. |
| Low, test corrected | test_usercf.py:196, `test_end_to_end_and_snapshot` | Changing only CSR values could never influence the vote loop, so that assertion could pass if history were aliased. Snapshot all consumed input arrays across fit/score and change caller-owned indices after fit. Original votes must survive. |

Checkpoint tests cover model ID/version, dataset/train and actual input identity,
orientation/format checks in the reader, archive and JSON integrity, shape, dtypes,
pointer bounds/order, index bounds/order/duplicates, diagonal, K, endpoint support,
finite positive weights and prediction replay. A pre-edit v1 artifact restored
with identical scores on every toy user. Retained-edge verification uses an int32
item mask and one slice of neighbor histories per source with work proportional
to the sum of those history lengths. A checksum detects accidental changes;
it supplies no publisher authenticity. The reader checks what is present.
Independently proving that an otherwise consistent artifact contains every winning
edge would require checking omitted candidates as well. Fit/oracle tests cover
that property of the producer. Valid weights, scoring and file layout are
unchanged, so model and format versions remain `"1"`.

### Train isolation and D04

Fit consumes the supplied train axes, positive CSR, aligned activity and D04
identity. Scoring uses its own snapshot and caller-supplied IDs. It opens no
partition files. The shared loader verifies the manifest and named train files;
the model has no artifact-discovery path. Synthetic held-out replacements leave
fits and votes unchanged. Unknown or zero-positive users, empty requests and
candidates without evidence yield no direct votes; duplicate candidate IDs yield
one key. The wrapper rejects unknown/ineligible users and nonpositive request K,
excludes prior observations including low ratings, and limits output to eligible
candidates. Partial evidence ranks first, followed by train-positive popularity
and ascending raw movie ID for ties. Both synthetic partitions check exact
ranking and diagnostic denominators.

### Bounded primary-train replay and handover

Using only manifest.json and the eight TRAIN_FILES copied into a fresh temporary
directory, load warm_topk_v1 and fit defaults. Sample 32 distinct nonempty rows
with NumPy default_rng(42), construct a synthetic partition with train.observed
as prior and empty relevance/ratings, and request 20 recommendations twice and
after v1 restoration. Every result matched, contained unique unseen candidates
and had the expected length. Reversing candidate input preserved the score map.
All CSR buffers matched after reload.

| Measured quantity | M07-C | M07-B |
|---|---:|---:|
| Train users × items | 5,400 × 3,662 | 5,400 × 3,662 |
| Train positives | 463,021 | 463,021 |
| Neighborhood shape | 5,400 × 5,400 | 5,400 × 5,400 |
| Edges / max degree / empty rows | 269,800 / 50 / 4 | 269,800 / 50 / 4 |
| CSR bytes | 2,180,004 | 2,180,004 |

Stored weight range was 0.0043046703–0.6728287, all finite. Processed fingerprint
`515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`,
train split `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`.
Real evaluation labels remained unopened. No ranking benchmark or tuning ran.

### Validation and decision

The 91 existing UserCF tests and 20 audit cases passed (111 total). Full pytest
passed 295 in 17.74 s. Repeating the full suite under the existing Coverage.py
7.18.0 passed 295 in 28.26 s. UserCF covered 254/262 statements and 78/84
branches, 95.95% combined. Unexecuted paths include capacity and arithmetic
guards, invalid mapping reconstruction, filesystem race/symlink checks and
unexpected manifest/archive member sets. Full Ruff, uv pip check (61 installed
packages), offline uv lock --check and whitespace checks passed. No new dependency.

GO for TV1 review. AI performed the independent derivation, reproductions,
remediation and local checks. TV1 human review of the math, test evidence
and phase transition is pending. M07-D still owns peak RSS, load cost after
retained-edge validation, cross-platform/repeated-process reproducibility,
concurrent/interrupted writes and integration coordination with E01.

## M07-D — Performance, reliability and integration validation

TV1 approved M07-C and authorized M07-D on 2026-12-21. The active branch is
`feat/m07-usercf`, with HEAD and live origin/main at
`e235b20729439e0fff1be86a4c36388aae48edf1`. The live remote also returned
`be13a3f1feb54a009cfebb0ee5601d5bb2209fe7` for
`feat/e01-evaluation-pipeline`. The local `feat/m07-usercf` has no remote head.
The initial working tree contains seven modified planning files and six untracked
M07 files, carrying forward A.2, B and C on that base. The unmodified baseline
passed 295 tests in 21.43 s, including all 111 UserCF cases. The C retained-edge
validation is present. D014, the eight-method scope and the prior evidence above
are preserved. The remote check was read-only.

### Frozen configuration and benchmark method

The approved CPU pilot remains binary cosine over positive histories, multiplied
by co-positive shrinkage and aggregated as a similarity-weighted sum of neighbor
votes (see the cited neighborhood research above, especially [Nikolakopoulos et
al.](https://arxiv.org/abs/2109.04584)). K=50, λ=10, support=1, B=256 are the
defaults. Co-counts are int32 CSR, cutoff ambiguity is resolved exactly, weights
are calculated in float64 and retained in float32, and scores accumulate in
float64. Candidate filtering, eligibility, ranking and fallback are D04's.
Block size is the sole experimental model parameter.

The primary benchmark receives an isolated directory containing `manifest.json`
and the eight named `TRAIN_FILES`. It verifies the prepared train bundle and
requires the primary ML-1M protocol. The input has 5,400 users, 3,662 items,
463,021 positives and the same processed/train fingerprints as M07-B/C. All
queries derive from train axes and observed history. Synthetic recommendation
partitions have empty ratings/relevance and explicitly selected positive-history
users. Zero-positive users are exercised directly through `score`, and their
rejection by the warm recommendation wrapper is checked. No real validation or
test labels were opened and no ranking-quality metrics or tuning were run.

The reusable [benchmark script](../../scripts/benchmark_usercf_train.py) follows
the M02-D benchmark's worker subprocess and Windows process-memory conventions.
It records wall/CPU times, working set, environment, fingerprints, configuration,
checkpoint sizes, latency summaries and semantic hashes in JSON. One full
fresh-process warm-up precedes five measured fresh-process default fits, two
fresh-process fits each at B=64/128/512, five fresh-process checkpoint loads and
a separate latency/scaling worker with a second fit on the same model instance.
The benchmark retains no persistent checkpoint files. The OS/file cache is warm
and each measured fit is the first fit in its Python worker. Train loading and
imports occur before the fit timer. The machine is shared with ordinary Windows
background activity. Timings are descriptive engineering evidence.

Process memory uses the Windows working set (RSS), including native sparse
allocations. A monitoring thread samples RSS with a requested 2 ms interval
(actual scheduling on Windows is coarser), and the OS reports the process's
lifetime high-water mark. The phase peak is the largest sampled/boundary RSS,
or the OS high-water mark if it increases during the phase. When an earlier
phase established a higher lifetime maximum, the phase-specific peak is a
sampled lower bound. Incremental peak is phase peak minus its starting RSS.
CPU time includes instrumentation overhead. Final CSR/history/mapping payloads
and end RSS are separate measurements. End RSS can retain allocator pages.

### Checkpoint reliability and remediation

M01/M02/D04 use new or empty destinations and immutable completed artifacts.
UserCF stages three files in a sibling `.usercf-*` temporary directory, then
copies each with exclusive creation, publishing `parameters.json` last. The
initial emptiness check is advisory, and exclusive file creation is the per-file
atomic operation that prevents competing writers from overwriting one another.
Publication of the three files can expose an incomplete directory. There is no
fsync or power-loss durability guarantee. A failed publication can leave a partial
destination that cannot be retried in place. Recover with a fresh directory.
Stale sibling stages are ignored and ordinary exceptions clean their own stage.
An abrupt process kill can leave a stage behind.

The M07-D synthetic tests deterministically synchronize two writers at the first
exclusive file creation and suspend the winner before the manifest. Exactly one
writer finishes. A reader rejects the incomplete artifact and subsequently
restores the winner's state. Multiple readers of completed immutable files and
three save/load cycles recover identical arrays and scores. A repeated save
rejects the occupied directory and leaves its bytes intact. Injection before
publication and partway through each of the three copies tests cleanup, missing
members, recovery and the partial destination policy. Mixed-generation NPZ and
manifest checks reject inconsistent files. A coherent replacement generation
can load if it meets the train/format/parameter constraints. External replacement
of an existing artifact or arbitrary concurrent directory mutation is unsupported.
The reader verifies a coherent snapshot of the bytes it actually consumes.

| Severity | Reproduction and observed pre-fix behavior | Local fix and regression |
|---|---|---|
| High, fixed | Save K=2 and K=1 toy checkpoints on the same train, replace the K=2 archive after the loader's checksum and before decompression. The loader returned a five-edge K=1 matrix under K=2 parameters instead of the original nine-edge snapshot. Retained edges were mathematically valid, so the C checks alone could not detect the substitution. | Read the NPZ bytes once, verify their SHA-256 and decompress precisely those bytes via `BytesIO`. `test_archive_replaced_after_checksum` restores the original matrix/scores and rejects the subsequent mixed artifact. |
| High, fixed | After D04 sidecar validation against train A, replace all files by a generation declaring train B with the same actual toy histories but a different train-split fingerprint. The old reader accepted the generation using stale validated metadata. | Hash the actual reread sidecar bytes and compare their parsed object with the already D04-validated metadata. `test_metadata_replaced_after_validation` rejects the mismatch before archive decompression. |

Both regressions failed against the C implementation, alongside nine passing
initial reliability cases. They then passed with the minimal UserCF-local fix.
Save layout, checksum algorithm, compatibility rules for valid v1 artifacts,
retained-edge verification and prediction semantics stay v1. The additional
compressed archive snapshot is temporary memory counted in the load benchmark.
The C limitation about omitted winning edges still applies to deliberately
forged, internally self-consistent manifests. Hashes establish integrity, without
publisher authentication or exhaustive validation of omitted neighbors. No
shared checkpoint infrastructure or other model was edited.

### E01 integration readiness

Live E01 remains unmerged at the pinned commit above. Its `runner.MODELS`
registers POP only. `resolve` requires planned membership, runtime registration,
matching D03 primary or sensitivity metadata/config hash, config ID and
`novelty_alpha`. The present M07 benchmark JSON includes all eight IDs, while
E01's version adds `novelty_alpha=1.0` and has the original seven IDs. The
temporary integration test initially reproduced a `KeyError: novelty_alpha`
after registering UserCF on the unmerged working tree. Reconcile the configuration
on integration by preserving both E01's field and D014's model list. This is a
branch integration dependency, without an identified D04 or UserCF API defect.

`tests/integration/test_usercf_e01.py` imports the actual pinned E01 modules into
a temporary directory with read-only `git show`. It verifies the unavailable-ID
guard, then adds `"usercf": (UserCF, UserCF.model_version)` only to the temporary
registry and reconciles both versions of the benchmark configuration in memory.
The synthetic fixture exercises CLI choice generation, version/config resolution
(CPU, no seed, four approved parameters), construction, fit, direct scoring,
save into an empty directory, D04 metadata validation, checkpoint load,
supported-first/fallback rankings, actual E01 public and runner-style evaluator
output equivalence and test-lock guards. The synthetic held-out inputs are toy
ratings. The production E01 branch, registry and benchmark JSON were untouched.

After TV2 accepts E01, add `from movie_rec.models.usercf import UserCF` and the
entry above to its existing `MODELS` mapping, preserving all registered models.
CLI choices derive from the mapping. The resolver already reads
`configs/models/usercf.json`. The expected invocation after registration and
authorization is `uv run --locked --extra pipeline python -m movie_rec.evaluation
<prepared-directory> --model usercf`. The runner uses `adapter(**params)`,
`fit(train)`, `save(checkpoint)`, and later `adapter.load(checkpoint, train)` for
a frozen test run. E01 requires pyarrow for Parquet evidence and includes it in
its pipeline extra. The current unmerged local environment has no pyarrow. The
actual full runner artifact/freeze/evidence path and reconciled lockfile remain
release gates with TV2. The test establishes adapter/evaluator readiness.
Executable benchmark integration remains pending. If the pinned commit is absent
in a clean clone, fetch the reviewed E01 ref to replay the isolated test. Missing evidence is a
pending release gate.

### Cross-platform review

Windows 11 CPU execution uses Path and TemporaryDirectory, exclusive file opens,
JSON UTF-8, portable SHA-256 and SciPy CSR/NumPy primitives. The reliability tests
exercise actual Windows publication/read semantics, including deterministic thread
synchronization. Tests use temporary directories under pytest's configured base.
No platform-specific production dependency was added. The benchmark reuses
the repository Windows working-set helper and has a Linux `/proc/self/statm`
and `resource.getrusage` measurement path. The existing CI job targets
`ubuntu-latest`, Python 3.12, locked extras, pytest and Ruff. WSL is not installed
locally. Linux tests, memory measurements and cross-OS v1 checkpoint exchange
are unexecuted and remain M07-E gates. Thread limits are applied in benchmark
child environments only.

### ML-20M bounded assessment (estimates and sampled train work)

GroupLens publishes ML-20M with 20,000,263 ratings, 138,493 users, 27,278
movies, at least 20 ratings per user, and half-star ratings. These are raw
dataset dimensions. A temporal D04-compatible train split and threshold would
determine the actual user/item axis and positive counts. Its data preparation
will need to handle half-star ratings. [Official README](https://files.grouplens.org/datasets/movielens/ml-20m-README.html)

The exact algorithm is governed by item posting lengths p_i, with ordered sparse
co-count work proportional to Σp_i², plus row-local sort costs roughly
Σn_u log(n_u) and exact comparison of the cutoff group. Very popular items
generate many overlapping user pairs, and densification can make n_u approach U.
The bound on one blocked int32 CSR product is 8BU + 4(B+1) bytes, before sparse
workspace, sorting, history, input operands and accumulated Top-K buffers.
The final float32 Top-50 upper bound is 8UK + 4(U+1) bytes. With 138,493 users,
B=256 can produce 35,454,208 entries (270.50 MiB), B=64 about 67.62 MiB, and
Top-50 at most 6,924,650 edges (53.36 MiB). A fully dense int32 CSR Gram would
need roughly 143 GiB and exceed int32 pointer capacity. Blocking is essential.

As an illustrative train scenario, assume 80% of raw ratings and the measured
ML-1M train positive fraction 463,021/800,168, giving about 9.26M positives.
If spread over the entire ML-20M movie axis, the minimum by Cauchy-Schwarz is
Σp_i² ≥ P²/I ≈ 3.14 billion contributions (12.2 times ML-1M). The measured
ML-1M popularity concentration factor IΣp_i²/P² is 4.39. A hypothetical same
factor produces 13.80 billion contributions (53.7 times). The theoretical
upper bound P×U is 1.28 trillion. A single movie liked by 35% of raw ML-20M users
would contribute 2.35 billion ordered pairs by itself. These assumptions are
scenarios for planning, with actual ML-20M train popularity and overlap unknown.
In the 9.26M-positive scenario the binary history payload is about 44.68 MiB,
the two int32 operands total 141.91 MiB and retained Top-K payload is about
53.36 MiB. The actual process additionally needs the much larger TrainBundle,
input copies, temporary products and native workspace. The measured machine has
15.71 GiB physical RAM, with 1.14 GiB available when checked after the benchmark
and validation runs (this amount varies with other processes). The system may
accommodate bounded blocks depending on concurrent RAM use, but memory capacity alone
does not establish a practical fit-time budget.

With 10% directed Gram density at the raw user dimension, the comparison-sort
work proxy U n log₂(n) is about 86 times the primary measured Gram proxy.
At 86.5% density it is approximately 911 times. More extensive exact cutoff
groups can add expensive Fraction arithmetic. The scenario calculations and the
sampled ML-1M product measurements below explain why user-count-only linear
extrapolation would be misleading. The current exact implementation is suitable
for the primary ML-1M pilot. ML-20M requires a separately approved scalability
design and actual train-only support/overlap profile and fit budget before using
it for a full benchmark. No ML-20M download, processing or algorithmic variant
was attempted.

### Repeated primary ML-1M performance results (measured)

Final replay used Windows 11 build 26300, Intel Core 5 210H (Intel64 Family 6 Model 186 Stepping 2),
12 logical CPUs, 16,869,351,424 bytes physical RAM, Python 3.12.16, NumPy 2.5.5,
SciPy 1.18.1 and pandas 3.1.2. All six child process thread variables
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS` were `1`. The benchmark was
replayed after the loader correction and final script edits, with validation
commands deferred until it completed. The first warm-up fresh worker fit took
3.977 s (3.922 CPU s). The following five fresh workers are the default fit
repetitions. RSS figures are MiB, wall and CPU durations seconds.

| Run | Train load | Fit wall | Fit CPU | Baseline RSS | Peak RSS | Incremental peak | End RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.230 | 3.985 | 3.859 | 127.027 | 151.117 | 24.090 | 135.191 |
| 2 | 0.226 | 3.122 | 3.094 | 126.570 | 150.754 | 24.184 | 134.848 |
| 3 | 0.186 | 2.831 | 2.672 | 126.773 | 151.309 | 24.535 | 135.234 |
| 4 | 0.176 | 3.147 | 3.062 | 126.449 | 151.320 | 24.871 | 135.039 |
| 5 | 0.226 | 4.024 | 3.875 | 126.254 | 150.973 | 24.719 | 134.891 |

Median fit is 3.147 s, range 2.831–4.024 s, sample SD 0.547 s (CV about 16%).
CPU median 3.094 s, range 2.672–3.875, sample SD 0.533 s. Train loading is
separately 0.176–0.230 s. The latency worker's first fit and repeated fit on
the same model instance took 5.254 s and 3.279 s respectively. The repeated
fit baseline/peak/end RSS were 136.78/158.01/138.14 MiB. During refit the previous
state remains published until the new fit succeeds, so transient coexistence
and allocator retention may raise RSS. The repeated fit produced the same
semantic evidence. The final neighborhood is exactly 269,800 edges and
2,180,004 bytes (2.079 MiB). The retained history and mapping arrays add
2,409,205 bytes, for 4,589,209 bytes (4.377 MiB) of model array payload in total.
The typical process working set drops from roughly 151 MiB peak to 135 MiB
after fit. This captures native workspace, input/history copies and allocator
effects in addition to the final model arrays.

#### Block-size and memory comparison

Each cell reports median and observed min–max for the stated repetitions.
The exact membership, canonical indices/indptr, stored weights, sampled score
maps and sampled recommendations matched across every block size.

| Block size | Runs | Fit wall s | CPU s | Peak RSS MiB | Incremental peak MiB | CSR bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 3.854 (3.698–4.009) | 3.766 (3.562–3.969) | 144.605 (144.477–144.734) | 17.676 (17.500–17.852) | 2,180,004 |
| 128 | 2 | 3.014 (2.988–3.040) | 2.883 (2.828–2.938) | 146.283 (146.180–146.387) | 19.602 (19.531–19.672) | 2,180,004 |
| 256 | 5 | 3.147 (2.831–4.024) | 3.094 (2.672–3.875) | 151.117 (150.754–151.320) | 24.535 (24.090–24.871) | 2,180,004 |
| 512 | 2 | 3.050 (3.012–3.087) | 2.969 (2.922–3.016) | 160.336 (160.254–160.418) | 33.348 (33.023–33.672) | 2,180,004 |

Block-size sample SDs for wall time were 0.220, 0.036, 0.547 and 0.053 s,
respectively. Peak RSS increases with B as expected. B=128 used less incremental
memory in these two runs, but its fit-time difference is within observed default
variability, so B=256 remains the approved default. All fits completed successfully
and the retained matrix is within the 2.081 MiB budget in the B design.

#### Recommendation latency

Seed 42 selected 48 distinct train users in each positive-activity band
(1–26, 27–110, >110 positives) and all four zero-positive users, requiring at
least one unseen train-catalog movie. After eight full recommendation warm-up
requests, each warm user was scored five times on deterministically sampled 100,
1,000 and full unseen candidates. The zero-positive users were scored 30 times
per size, with empty direct scores. The warm wrapper excludes them. D04 full
recommendations use all unseen candidates and request K=5,20,100 five times per
warm user. The wrapper includes candidate construction, validation, scoring,
ranking and fallback. Direct `score` measures only the scoring entry point on
preconstructed candidates, including raw ID mapping. K is an output count for
recommendation only. Latencies are milliseconds, throughput is sequential
requests divided by their total timed service time, without client/network
overhead. Percentiles use empirical linear interpolation. Repeated requests
on a small number of users, especially zero-positive, limit tail generalization.

| Entry point / cohort / size or K | Requests | Candidate min–max | Median ms | P95 ms | P99 ms | Max ms | Requests/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Score / low / 100 | 240 | 100 | 0.531 | 1.122 | 1.510 | 1.657 | 1703.8 |
| Score / low / 1000 | 240 | 1000 | 1.212 | 2.191 | 2.598 | 3.496 | 761.8 |
| Score / low / full | 240 | 3518–3659 | 2.832 | 4.486 | 5.339 | 10.725 | 328.7 |
| Score / medium / 100 | 240 | 100 | 0.956 | 1.938 | 3.175 | 4.417 | 926.1 |
| Score / medium / 1000 | 240 | 1000 | 1.730 | 3.975 | 8.421 | 19.732 | 473.3 |
| Score / medium / full | 240 | 3393–3628 | 3.498 | 8.657 | 15.763 | 23.803 | 222.8 |
| Score / high / 100 | 240 | 100 | 1.796 | 3.024 | 3.540 | 3.919 | 525.5 |
| Score / high / 1000 | 240 | 1000 | 2.725 | 4.263 | 4.621 | 5.032 | 351.4 |
| Score / high / full | 240 | 2422–3523 | 5.092 | 7.450 | 8.473 | 9.271 | 193.0 |
| Score / zero / 100 | 120 | 100 | 0.131 | 0.215 | 0.337 | 0.523 | 6941.7 |
| Score / zero / 1000 | 120 | 1000 | 0.897 | 1.137 | 1.188 | 1.670 | 1065.4 |
| Score / zero / full | 120 | 3597–3657 | 3.115 | 3.597 | 4.430 | 4.965 | 314.2 |
| **All score** | **2520** | **100–3659** | **1.971** | **5.837** | **7.781** | **23.803** | **425.3** |
| Recommend / low / 5 | 240 | 3518–3659 | 4.926 | 8.346 | 11.225 | 26.309 | 189.1 |
| Recommend / low / 20 | 240 | 3518–3659 | 5.030 | 8.711 | 12.364 | 16.466 | 186.1 |
| Recommend / low / 100 | 240 | 3518–3659 | 5.137 | 7.546 | 9.113 | 9.413 | 191.7 |
| Recommend / medium / 5 | 240 | 3393–3628 | 6.185 | 16.082 | 27.730 | 33.009 | 127.6 |
| Recommend / medium / 20 | 240 | 3393–3628 | 6.212 | 17.519 | 28.012 | 35.738 | 125.6 |
| Recommend / medium / 100 | 240 | 3393–3628 | 6.379 | 14.211 | 22.633 | 26.808 | 128.9 |
| Recommend / high / 5 | 240 | 2422–3523 | 8.937 | 12.218 | 14.504 | 16.113 | 112.7 |
| Recommend / high / 20 | 240 | 2422–3523 | 8.616 | 11.959 | 13.185 | 14.051 | 115.1 |
| Recommend / high / 100 | 240 | 2422–3523 | 8.774 | 12.523 | 15.836 | 24.000 | 113.6 |
| **All recommend** | **2160** | **2422–3659** | **6.381** | **12.652** | **20.513** | **35.738** | **136.8** |

Scoring cost generally rises with candidate count and the activity of retained
neighbors. Even zero-positive direct requests perform raw candidate validation
and mapping, which explains their size-dependent latency. The complete wrapper
adds ranking/contract checks, and D04 fills any shortfall with train popularity.
The C oracle and the D reliability/integration fixtures independently check
supported-first ordering, fallback, exact scores and unseen candidate restrictions.

#### Checkpoint performance (five default repetitions)

Each v1 checkpoint consists of a 1,354,998-byte NPZ, 799-byte model metadata
JSON and 525-byte parameters JSON (1,324 JSON bytes, 1,356,322 bytes total,
approximately 1.293 MiB). The five artifact pairs were saved in the fit worker
and restored in a new worker with the same isolated train. No checks were disabled.
The retained-vote validation function was timed by wrapping the original method,
which executed normally and returned its checks before state publication.

| Phase | Wall median s (min–max) | Sample SD s | CPU median s | Baseline RSS MiB | Peak RSS MiB (min–max) | Incremental peak MiB | End RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Save | 0.203 (0.141–0.222) | 0.035 | 0.172 | 135.020 | 137.250 (136.891–137.602) | 2.387 | 136.375 |
| Load | 0.813 (0.367–0.868) | 0.217 | 0.750 | 128.270 | 135.465 (134.957–135.551) | 7.117 | 134.121 |

Individual save times were 0.203, 0.164, 0.141, 0.222, 0.212 s. Loads were
0.367, 0.608, 0.813, 0.866, 0.868 s. Retained-edge validation alone had median
0.786 s (0.344–0.836, SD 0.214 s), accounting for the median 96.3% of load time
across paired observations. The load phase retains the history and CSR and
temporarily reads and verifies the compressed bytes. Save and load peak numbers
are sampled phase bounds because a larger lifetime high-water mark could have
occurred during the earlier fit or train load, as recorded in the JSON.
Median refit/load ratio is 3.87× (load approximately 26% of fit time), so
checkpoint restoration remains worthwhile with the correctness checks enabled.

#### Reproducibility evidence

Every warm-up/fit/restore/latency worker and the repeated fit within one process
produced identical semantic fingerprints. The script compares separately the
canonical CSR indices and indptr (membership), float32 data, score maps from
three candidate sizes for a deterministic 28-user sample (24 warm, four zero)
including reversed candidate order, and 72 complete warm wrapper results at
K=5/20/100. Hashing the semantic arrays excludes archive compression metadata.
The new three-cycle/concurrent-read regression additionally compares actual
arrays and scores. Byte-identical archives are outside the compatibility guarantee.

| Semantic data | SHA-256 fingerprint |
|---|---|
| Membership (`indices`, `indptr`) | `84283f139dc654f34292b31556deb93e0f5fc44252b49a864c7b8f9d92636f06` |
| Weights (`data`) | `885198ca65198239163bb1ef34f88c9a217b591176bc3c732724b28d74b8ebee` |
| Candidate scores | `5f7e8e3016821efd6aed119edd93215e350ddb9fb4e47ced41d1a11028ddfe57` |
| Recommendation results | `6cff2ae664e4e77dfa711ada14ff0ab01f848a2c3f1651484658b426e13a8dea` |

#### Sampled scaling evidence and fit-time scenarios

For seed 42 nested subsets of the same train users, ordered co-count contribution
counts include self and the product Gram nnz includes the diagonal. Each sparse
int32 product is computed by B=256 blocks, with no full Gram retained. Product
time excludes weight calculation, row sorting, retention and model construction.
The largest-ten popularity contribution is the sum of their squared supports
divided by the total. These observed measurements are ML-1M subsets only.

| Users | Positives | Σp_i² | Gram nnz | Max block nnz | Largest item support | Top 10 contribution | Product s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,350 | 118,805 | 16,282,135 | 1,571,933 | 305,914 | 611 | 14.70% | 0.055 |
| 2,700 | 237,415 | 65,872,845 | 6,286,641 | 609,165 | 1,188 | 14.75% | 0.213 |
| 5,400 | 463,021 | 257,162,343 | 25,209,874 | 1,228,040 | 2,423 | 15.12% | 0.899 |

Subsampling users nearly quadrupled the measured co-count work each time the
user count doubled with the same catalog. The corresponding Gram density
remains about 86%. Separate cProfile instrumentation on a full fit observed
889 Fraction constructions, with measured Fraction-method self times totaling
about 0.005 s. That excludes other cutoff sorting work and interpreter/profile
overhead. Worst-case large tie groups can still make exact rational comparison
expensive. The independent C tests establish correctness near the cutoff.

For scale planning only, multiplying the measured 0.899 s product time by the
uniform or same-concentration work factors above (12.2 or 53.7), and multiplying
the remaining default median fit time (3.147−0.899 s) by the corresponding
10% or 86.5%-density sorting proxies (86 or 911), gives illustrative totals of
about 3.4 or 35 minutes. These two conditional projections assume unchanged
cost per work unit, while row size, locality, sparse workspace and exact tie
groups can alter it materially. ML-20M actual dimensions after split,
popularity distributions, block densities and process RAM must be measured
before a defensible full fit-time estimate is available.

#### Same-input context (existing POP and ItemCF)

One fresh-process fit per existing adapter used its current defaults, the same
isolated train, single-thread environment, and the same 48-user-per-warm-band
sample as the UserCF latency run. Each warm user requested K=20 five times,
after eight warm-up requests. Figures are engineering context from separate
processes, with only one comparator fit each. No relevance metrics were measured.

| Model | Fit wall s | Fit CPU s | Fit peak RSS MiB | Fit incremental MiB | Low p50/p95 ms | Medium p50/p95 ms | High p50/p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| POP | 0.00049 | Below timer resolution | 126.61 | 0.04 | 10.168/14.746 | 10.247/14.649 | 10.315/14.627 |
| ItemCF | 1.529 | 1.516 | 143.08 | 17.27 | 4.861/5.461 | 5.862/8.035 | 7.317/11.068 |
| UserCF (default fit medians) | 3.147 | 3.094 | 151.12 | 24.54 | 5.030/8.711 | 6.212/17.519 | 8.616/11.959 |

UserCF's larger and denser user-axis product costs more fit work than M02's
item-axis product. The POP fit snapshots precomputed train popularity with negligible extra
working set, but the complete shared wrapper ranks its large supported catalog.
These observations depend on workload and host scheduling and establish resource
feasibility only.

### Reproduction commands and evidence files

Run from the repository root with the locked `eda` and `pipeline` extras. Use
a fresh isolated output directory. On Windows PowerShell the following commands
copy the exact train-only allowlist, verify the bundle and run the repeated
benchmark. The final Windows run used the isolated directory
`artifacts/m07d-train-gyxe4pdd`. The equivalent reproduction below uses a new name.

```powershell
uv sync --locked --group dev --extra eda --extra pipeline
@'
from pathlib import Path
from shutil import copyfile
from movie_rec.data.prepared_io import TRAIN_FILES, load_train_bundle
source = Path('data/processed/ml1m/warm_topk_v1')
target = Path('artifacts/m07d-replay-train')
target.mkdir(exist_ok=False)
(target / 'train').mkdir()
for name in ['manifest.json', *sorted(TRAIN_FILES)]:
    copyfile(source / name, target / name)
train = load_train_bundle(target)
print(train.mapping.shape, train.positive.nnz, train.metadata)
'@ | .\.venv\Scripts\python.exe -
.\.venv\Scripts\python.exe scripts/benchmark_usercf_train.py artifacts/m07d-replay-train |
    Set-Content -LiteralPath artifacts/m07d-benchmark-replay.json -Encoding UTF8
```

On Linux, after the same allowlisted copy, the intended entry point is
`uv run --locked --extra pipeline python scripts/benchmark_usercf_train.py
artifacts/m07d-replay-train > artifacts/m07d-benchmark-replay.json`. Linux
execution is a release gate. The JSON supports independent recalculation of
medians, standard deviations, peaks, checkpoint ratios and semantic equality.
PowerShell UTF-8 output may include a BOM. Read with `encoding="utf-8-sig"`.

The contextual POP and ItemCF measurements used the following equivalent Python
snippet in a fresh process for each model argument (`pop` and `itemcf`), setting
the same six thread environment variables to `1` before launching Python.

```python
import json, sys
from pathlib import Path
from time import perf_counter
import numpy as np
sys.path.insert(0, "scripts")
from benchmark_usercf_train import measure, sample_users, synthetic_partition
from movie_rec.data.prepared_io import load_train_bundle
from movie_rec.evaluation.recommendation import recommend_with_fallback
from movie_rec.models.itemcf import ItemCF
from movie_rec.models.pop import MostPopular

train = load_train_bundle(Path("artifacts/m07d-replay-train"))
model_id = sys.argv[1]
params = json.loads(Path(f"configs/models/{model_id}.json").read_text())["params"]
model = {"pop": MostPopular, "itemcf": ItemCF}[model_id](**params)
_, fit = measure(lambda: model.fit(train))
sample = sample_users(train, 48)
partition = synthetic_partition(train, sample)
for user in partition.eligible_user_ids[:8]:
    recommend_with_fallback(train, partition, model, user, 20)
print(model_id, fit)
for group, rows in sample.items():
    if group == "zero":
        continue
    times = []
    for row in rows:
        user = int(train.mapping.users.decode(row))
        for _ in range(5):
            start = perf_counter()
            recommend_with_fallback(train, partition, model, user, 20)
            times.append((perf_counter() - start) * 1000)
    print(group, len(times), np.median(times), np.percentile(times, 95))
```

Local aggregate results are in ignored `artifacts/m07d-benchmark-final.json`,
`artifacts/m07d-context-comparison.jsonl` and `artifacts/m07d-coverage.json`.
The initial performance replay overlapped correctness checks and was superseded
by the final sequential benchmark. Final JSON records this base revision and
the exact source hashes below. The `.usercf-*` stages and benchmark checkpoint
directories were temporary, and the isolated train input remains local/ignored.

| File | SHA-256 of measured version |
|---|---|
| `src/movie_rec/models/usercf.py` | `bddc8b2e61413556aabe66be3819a03fc8168825ad8904e3db03ad08d8772272` |
| `scripts/benchmark_usercf_train.py` | `d4520b72e417b86f7091f6a90c94ccba56e12f253e783b0aef766556aa25527e` |
| `configs/models/usercf.json` | `c6f037b710088095beadccce8fe7cfbdc1470f3a43f1a90f6ad008a62a5e23ba` |
| `uv.lock` | `c547d70b824dfd0174392407f3bc7a512f887720a3de39b89c5cf4b2eb19e98d` |

Processed fingerprint `515f4540dd4f562784b410c8423befa2b8d0a2565d3a4790b35db1795a30cf9c`.
Train split fingerprint `9c660c3df74e284309999cbcfe3627bf32d7b472a9b612f28bd433a4cc190c3f`.

### Final checks and decision

| Check | Result |
|---|---|
| Pre-validation full baseline | 295 passed, 21.43 s |
| Existing UserCF unit, independent reference and C audit suite | 111 passed, 4.89 s |
| New D reliability and E01 contract suite | 13 passed, 3.08 s (12 reliability, 1 E01, zero skips on this machine) |
| Final full pytest | 308 passed, 28.60 s |
| Full pytest under Coverage.py 7.18.0, branch measurement | 308 passed, 28.58 s |
| UserCF statement, branch, combined coverage | 261/269 (97.03%), 80/86 (93.02%), 96.06% combined |
| Repository source combined coverage | 82.27% (2,125/2,514 statements, 488/662 branches) |
| All instrumented source including temporary E01 modules | 78.50% combined |
| Ruff | Passed |
| Dependency compatibility | uv pip check passed, 61 packages |
| Lock verification | uv lock --check --offline passed, 66 resolved packages |
| Tracked diff whitespace check | Passed |

Reproduce tests and lint with the locked environment (PowerShell paths below).
Use distinct fresh `--basetemp` paths where required. For coverage, use the
existing local Coverage.py 7.18.0 tooling, without changing project dependencies.
On the measured machine that module was located in the existing uv cache and
provided on PYTHONPATH for the coverage command only.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_usercf.py tests/unit/test_usercf_reference.py tests/unit/test_usercf_audit.py -p no:cacheprovider --basetemp artifacts/m07d-existing-replay -q
.\.venv\Scripts\python.exe -m pytest tests/unit/test_usercf_reliability.py tests/integration/test_usercf_e01.py -p no:cacheprovider --basetemp artifacts/m07d-new-replay -q
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp artifacts/m07d-final-replay -q
$env:COVERAGE_FILE='artifacts/m07d-replay.coverage'
# With Coverage.py 7.18.0 available to the interpreter:
.\.venv\Scripts\python.exe -m coverage run --branch --source=movie_rec -m pytest -p no:cacheprovider --basetemp artifacts/m07d-coverage-replay -q
.\.venv\Scripts\python.exe -m coverage report
.\.venv\Scripts\python.exe -m coverage json -o artifacts/m07d-coverage-replay.json
.\.venv\Scripts\ruff.exe check .
uv --no-cache pip check
uv --no-cache lock --check --offline
git diff --check
```

M07-D changed only the UserCF loader and this method note, adding the dedicated
train-only benchmark script, reliability tests and read-only E01 integration
fixture. Prior planning changes, model configuration, reference/oracle tests and
shared files stay as approved. The two High artifact-consistency defects are
resolved, with no open Critical or High correctness finding within the tested UserCF
contract. The model and format version both stay `"1"`.

Remaining M07-E release requirements are TV1's human review of evidence and
mathematical tests, a clean-checkout locked-environment replay, actual Linux CI
and cross-OS checkpoint compatibility, TV2's accepted E01 registry/config/lockfile
reconciliation plus full synthetic runner artifact and freeze/test path, then
the common validation search plan and authorization for later ranking evaluation.
ML-20M needs a separate scalability assessment/design phase before full fitting.
No release, PR, push or merge has been performed. AI assisted with local race
reproductions and correction, benchmark tooling, synthetic interface tests and
aggregate analysis. TV1 human verification of those measurements and the phase
transition is pending.

**CONDITIONAL GO for M07-E review.** M07-D's Windows/train-only and isolated
integration acceptance evidence is complete. The listed release gates remain
open because E01 is unmerged and Linux execution was unavailable.

**M07-D — Ready for M07-E.** Await explicit TV1 approval before starting M07-E.

## M07-E — Release and handover (TV1 authorized)

TV1 approved M07-D and authorized the release candidate, publication and PR
for independent merge review. The fetched base and remote main both matched
`e235b20729439e0fff1be86a4c36388aae48edf1`, with unmerged E01 at
`be13a3f1feb54a009cfebb0ee5601d5bb2209fe7`. No main synchronization was
needed. The sections above are historical stage evidence.

### Frozen model

| Setting | Release value |
|---|---|
| Model ID / model version / checkpoint format | usercf / "1" / "1" |
| Similarity | binary cosine times co-positive shrinkage |
| Aggregation | similarity-weighted sum of positive votes |
| Neighborhood / shrinkage / minimum support / block | 50 / 10 / 1 / 256 |
| Backend | CPU sparse CSR, int32 co-counts and indices |
| Precision | float64 weight calculation and accumulation, float32 retained weights |
| Selection | exact mathematical cutoff comparisons, ascending raw user ID for ties |
| Candidate and fallback policy | shared D04 |

For distinct users u and v, count shared positive movies c and divide by the
geometric mean of their complete positive-history lengths to obtain cosine.
Multiply by c/(c+10), keep the 50 strongest eligible neighbors per query user,
and sum their stored weights for each supported candidate. The research
references and rationale are in the preceding sections (Breese et al.,
Herlocker et al., Nikolakopoulos et al.). Unsupported scores are omitted.
D04 excludes prior rated movies and appends popularity fallback when needed.
Defaults are frozen for release of the adapter, and ranking-quality selection
remains a future approved validation task.

### Correctness and checkpoint guarantees

The production adapter and frozen JSON are byte-identical to the approved
M07-D sources. The C retained-weight/shrinkage audit and D same-byte NPZ and
metadata replacement regressions all passed again. The loader validates train
identity, positive-history fingerprint, parameter and file checksums, canonical
CSR structure, support and each persisted weight against train and declared
parameters. It decodes the verified archive bytes and compares the parsed
metadata snapshot to the validated train metadata. Hashes detect corruption,
retained-edge checks establish semantic consistency, and cryptographic
authenticity would require separate trusted signing. Arbitrary externally
modified checkpoints may omit valid neighbors, so full Top-K completeness
is outside load validation.

Save into a fresh or empty directory. Files are staged, published exclusively
and the manifest is written last. Concurrent protocol-following writers cannot
overwrite one another, readers of complete immutable checkpoints receive
equivalent predictions, and incomplete or mixed publication is rejected.
Recovery uses a fresh directory after an interruption. Publication spans
three files and provides no multi-file transaction or crash-durability guarantee.
See M07-D for the precise race scenarios and reliability tests.

### Local setup, fitting and recommendations

From a repository-root checkout with Python 3.12 and uv:

```bash
uv sync --locked --group dev --extra eda --extra pipeline
uv lock --check
uv pip check
```

Read [D01 licensing and acquisition](../03_datasets.md) before provisioning
MovieLens 1M locally. Follow `python -m movie_rec.data` and the D03 preparation
workflow (`python -m movie_rec.data.prepare --protocol warm_topk_v1`, with
the locked pipeline extra) to provision the standard prepared input.
Model fitting consumes only `load_train_bundle` and never loads held-out labels.
For a physically isolated train input, copy exactly manifest.json and TRAIN_FILES
as described in M07-D. The following Python example assumes the isolated
manifest and train directory at artifacts/m07e-smoke-train.

```python
import json
from pathlib import Path
from movie_rec.data.prepared_io import load_train_bundle
from movie_rec.models.usercf import UserCF

config = json.loads(Path("configs/models/usercf.json").read_text())
train = load_train_bundle(Path("artifacts/m07e-smoke-train"))
model = UserCF(**config["params"])
model.fit(train)
checkpoint = Path("artifacts/usercf-v1-checkpoint")
model.save(checkpoint)
restored = UserCF.load(checkpoint, train)
```

For score-only usage, pass raw user ID and a sequence of candidate raw item IDs
to `model.score(user_id, candidate_ids)`. For ranking, the caller supplies a
D04 partition and uses `recommend_with_fallback(train, partition, restored,
user_id, k)` from `movie_rec.evaluation.recommendation`. See the synthetic
contract test for a complete executable example including candidate exclusion,
supported-first ranking, and fallback. No evaluation partition is needed by fit
or checkpoint operations.

### Release evidence and reproduction

Local Windows validation measured 308 full-suite passes with zero skips,
124 UserCF-related default-suite cases, and one additional actual pinned E01
replay (125 UserCF-related tests together). UserCF coverage stayed 261/269
statements and 80/86 branch paths, 96.06% combined. Ruff, locked resolution,
installed dependency compatibility and whitespace check passed. M01, M02 and
D04 tests were included in the full suite.

A bounded isolated ML-1M train smoke reproduced 5,400 users, 3,662 items,
463,021 positives, 269,800 directed neighbors, maximum degree 50 and four
empty neighborhoods. Retained weights were finite, positive and <= 1.
Sampled score maps were candidate-order invariant; repeated recommendations,
seen-item exclusion and checkpoint restoration matched. All four semantic
fingerprints exactly matched M07-D. Prior repeated performance evidence is
preserved: median fit 3.147 s, peak RSS 151.117 MiB, save 0.203 s, load 0.813 s,
2.079 MiB neighborhood CSR and approximately 1.293 MiB checkpoint. These are
M07-D Windows measurements, not fresh timing runs. See the earlier tables
for variability and request latency.

The 52,408-byte generated `artifacts/m07d-benchmark-final.json` is retained
locally according to artifacts/README.md and .gitignore. It is reproducible
using the isolated-copy command in M07-D and:

```bash
uv run --locked --extra pipeline python scripts/benchmark_usercf_train.py artifacts/m07d-replay-train > artifacts/m07d-benchmark-replay.json
```

For a bounded replay on a fresh isolated train directory, run one fit/save
and one load worker instead of the repeated benchmark:

```bash
uv run --locked --extra pipeline python scripts/benchmark_usercf_train.py artifacts/m07e-smoke-train --worker fit --checkpoint artifacts/m07e-replay-checkpoint
uv run --locked --extra pipeline python scripts/benchmark_usercf_train.py artifacts/m07e-smoke-train --worker load --checkpoint artifacts/m07e-replay-checkpoint
```

Compare the evidence fields of both worker JSON outputs to the M07-D fingerprints.
Use a fresh checkpoint directory each time. The default suite is data-independent.

```bash
uv run --locked --extra eda --extra pipeline pytest
uv run --locked --extra eda --extra pipeline pytest tests/unit/test_usercf.py tests/unit/test_usercf_reference.py tests/unit/test_usercf_audit.py tests/unit/test_usercf_reliability.py tests/integration/test_usercf_e01.py
uv run --locked --extra eda --extra pipeline ruff check .
git diff --check
```

Coverage.py 7.18.0 is optional measurement tooling outside the project lock.
With it available to the interpreter, run `python -m coverage run --branch
--source=movie_rec -m pytest` and `python -m coverage report`.

### E01 and platform status

The default integration test contains a self-contained synthetic contract
fixture covering frozen config, version, empty-directory checkpoint, D04
metadata, candidate exclusion and supported-first fallback. It has no Git or
external source dependency. The actual historical E01 runner/evaluator test
was retained as an explicit pinned replay in the [R01 source snapshot](https://github.com/baohoccode-web/movie-recommendation-dm/blob/5dfb5e8d36e0468e8126341087b5c285f7923f66/tests/integration/e01_pinned_replay.py), against E01 revision `be13a3f1feb54a009cfebb0ee5601d5bb2209fe7`. This was a pre-merge compatibility check, not part of default pytest collection. The E01 feature branch has since been deleted after merge; the replay remains in Git history and is no longer maintained on main. Current integration tests exercise the merged E01 registry and adapters.

The pinned replay passed against real E01 source and toy inputs. Once E01 is
accepted, add the UserCF import and `"usercf": (UserCF, UserCF.model_version)`
to its existing MODELS map, preserve all other entries, reconcile the planned
eight IDs and E01's novelty_alpha=1.0, verify the accepted lockfile and run
synthetic full runner artifact/freeze/test guard validation with TV2.
Full executable benchmark integration remains pending E01 acceptance.

Windows roundtrips and races have been verified. Clean-checkout and GitHub
Linux checks are release publication gates, with their actual results recorded
in the release PR. Bidirectional Windows/Linux checkpoint exchange remains
unverified until suitable exchange infrastructure is available. Linux CI
alone cannot establish that interoperability.

Known limitations include popularity and activity bias, sparse/zero-positive user
fallback, unsupported zero-positive items and absence of calibration across users.
The blockwise algorithm bounds retained CSR to O(U*K) and block workspace
but overlap products and row sorting can still approach quadratic user work.
ML-20M has only conditional estimates from ML-1M subsets above, and full
ML-20M fitting requires a separate scalability assessment.

### Review checklist

- [x] D014 eight-model scope and D04 contract preserved.
- [x] Frozen v1 configuration, mathematical references and three High regressions verified.
- [x] Full local suite, UserCF checks, coverage, Ruff, lock and dependency checks.
- [x] Train-only ML-1M smoke and checkpoint equivalence.
- [x] Synthetic clean-checkout fixture and explicit pinned E01 replay.
- [x] Generated data, checkpoints and per-run evidence excluded from release.
- [ ] Clean-checkout locked replay and published-head Linux CI (see PR evidence).
- [ ] Bidirectional checkpoint exchange (separate platform requirement).
- [x] E01 registration and full synthetic runner integration (see [E01 integration](e01.md)).
- [ ] Independent TV1 review and merge authorization.

AI assisted with the release review, contract-test separation, documentation
and validation commands. TV1 approved the stage transition. Independent
human verification of the final diff, math, test evidence and release decision
remains with TV1.

## S01 — Checkpoint simplification

UserCF now writes the three v1 checkpoint files directly into a new or empty
directory, with exclusive creation and `parameters.json` last. An interrupted
save may leave a partial directory. Retry in a fresh directory. Loading uses
the D04 metadata check, file checksums and `np.load(..., allow_pickle=False)`,
then validates and restores the CSR. It no longer recalculates retained-edge
weights, reparses metadata or snapshots archive bytes for concurrent file
replacement. Load accepts filesystem links subject to the same compatibility
and integrity checks. Completed checkpoint files are expected to stay unchanged
during loading.

The v1 layout, model version, configuration fingerprint, file checksums and
train-input fingerprint are retained for compatibility and independent
`UserCF.load()` calls, including detection of accidental edits, mixed files and
stale in-memory mappings or positive history. CSR shape, dtypes, canonical
structure, finite positive weights, diagonal, degree and minimum train activity
constraints remain checked. E01 still verifies its own run inventory and frozen
configuration. Deliberate semantic alterations with recomputed checksums are
outside this load workflow. The fitting algorithm and score/ranking behavior
are unchanged. The benchmark script no longer times the removed edge check.
Historical M07 evidence above refers to the original implementation.

Verification on Python 3.12 used the four `test_usercf*.py` unit modules and
`test_usercf_e01.py`, `test_e01_adapters.py`, `test_evaluator.py` integration
modules (156 passed, one pytest cache permission warning). Ruff passed.
On synthetic train inputs, default, nondefault and empty-neighborhood
configurations gave identical CSR buffers, 72 exact score comparisons, 72
ranking comparisons and 12 shared-fallback comparisons, including loading
old v1 checkpoints with the new loader and new checkpoints with the old loader.
`usercf.py` decreased from 387 to 343 lines. AI assisted with implementation
and local checks. Human review remains with TV1. The full regression suite and
historical train benchmarks were deferred as planned. No real test labels were
accessed.
