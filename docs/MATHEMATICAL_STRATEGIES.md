# Mathematical Strategies & Critical Analysis for Ultra-Fast $k$-Medoids

This document provides a rigorous, unified mathematical exploration and critical audit of all candidate algorithmic families for ultra-fast weighted $k$-medoids clustering. Every strategy is specified using a single collision-free notation and evaluated across five mandatory dimensions: **(a) Mathematical Formulation**, **(b) Explicit Assumptions**, **(c) Asymptotic Time & Space Complexity**, **(d) Objective Quality Guarantees & Trade-offs**, and **(e) Critical Failure Modes, Edge Cases, and Key Bottlenecks**.

---

## 0. Unified Problem Formulation, Metric Taxonomy, Asymmetric Convention, & Universal Edge Cases

### 0.1 Canonical Symbol Table

The following symbol table is strictly unified and collision-free across this document and `docs/DESIGN_PLAN.md`:

| Symbol | Mathematical Meaning | Code / Contract Alignment & Disambiguation |
|---|---|---|
| $X = \{x_1, \dots, x_n\}$ | Input dataset of $n = \lvert X \rvert \ge 1$ objects; $X \in \mathbb{R}^{n \times d}$ in coordinate mode | $0$-indexed `[0, n)` in Python contracts (`medoid_indices`, `labels`) |
| $d$ | Ambient feature dimension when $X \subset \mathbb{R}^d$ | Distinct from dissimilarity function $d(\cdot,\cdot)$ (2 args) and matrix $\mathbf{D}$ |
| $D_{\text{doub}}$ | Doubling dimension of metric space $(X, d)$ | Distinct from matrix $\mathbf{D}$ |
| $\mathbf{D} \in \mathbb{R}^{n \times n}$ | Pairwise dissimilarity matrix with $D_{oc} = d(x_o, x_c)$ | Strictly **object-to-medoid** convention (row $o$ = object, col $c$ = candidate) |
| $d(x_o, x_c)$ | Directed non-negative dissimilarity from object $x_o$ to candidate $x_c$ ($d \ge 0$) | Binary operator $X \times X \to \mathbb{R}_{\ge 0}$ |
| $w = (w_1, \dots, w_n)$ | Non-negative sample weights, $w_o \ge 0$, $W_{\text{tot}} = \sum_{o=1}^n w_o > 0$ | Unweighted default: $w_o = 1$ ($W_{\text{tot}} = n$) |
| $k \in \{1, \dots, n\}$ | Target number of medoids (`n_clusters`) | Must satisfy $1 \le k \le n$ |
| $M = \{m_1, \dots, m_k\}$ | Ordered tuple/set of $k$ distinct medoid indices in $\{1,\dots,n\}$ | $0$-indexed `medoid_indices` in `[0, n)` |
| $\mathrm{TD}(M)$ | Weighted Total Deviation: $\mathrm{TD}(M) := \sum_{o=1}^n w_o \min_{m \in M} d(x_o, m)$ | Matches `PROJECT.md` `total_deviation` / `inertia_` ($\mathrm{TD}_X(M)$ when domain explicit) |
| $\mathrm{OPT}_k$ | Global minimum objective $\min_{M \subseteq \{1..n\},\, \lvert M \rvert = k} \mathrm{TD}(M)$ | Also written $\mathrm{OPT}$ when $k$ is clear |
| $n_1(o), n_2(o)$ | Nearest & second-nearest medoid **slot indices** in $\{1, \dots, k\}$ for object $x_o$ | Deterministic tie-break: smallest slot index; avoids collision with $s(x)$ and $s(i)$ |
| $d_1(o), d_2(o)$ | Nearest & second-nearest medoid distances: $d_1(o) = d(x_o, m_{n_1(o)})$, $d_2(o) = \min_{i \neq n_1(o)} d(x_o, m_i)$ | $d_2(o) = +\infty$ when $k=1$; matches $d_1, d_2$ without $d_s$ vs $s(x)$ clash |
| $C_i, W_i, n_i$ | Cluster $C_i = \{o : n_1(o) = i\}$, weight $W_i = \sum_{o \in C_i} w_o$, cardinality $n_i = \lvert C_i \rvert$ | $\sum_{i=1}^k W_i = W_{\text{tot}}$ |
| $s(x), S$ | Coreset per-unit-weight sensitivity of $x$ and total sensitivity $S = \sum_{x \in X} w_x s(x)$ | Distinct from $n_2(o)$ and Elkan half-distance $s(i)$ |
| $s(i)$ | Elkan inter-medoid half-distance: $\frac{1}{2}\min_{j \neq i} d(m_i, m_j)$ | Used exclusively in §2.2 |
| $c_d$ | Asymptotic cost of one dissimilarity evaluation $d(x_o, x_c)$ | $O(1)$ precomputed lookup; $\Theta(d)$ for dense $\mathbb{R}^d$ norms; $\Theta(L^2)$ for DTW |
| $\epsilon, \delta$ | Approximation tolerance $\epsilon \in (0,1)$ and failure probability $\delta \in (0,1)$ | Mandatory complexity parameters |
| $\sigma_a$ | Arm standard deviation / sub-Gaussian scale proxy for arm $a$ | Distinct from Elkan medoid shift $\Delta_i^{\text{shift}}$ and swap gap $\Delta_a$ |
| $\Phi$ | Aspect ratio $\Phi = \frac{\max_{x \neq y} d(x,y)}{\min_{d(x,y) > 0} d(x,y)}$ | Measures dynamic range of positive distances |
| $\tau_{\text{tol}}$ | Relative floating-point convergence tolerance ($\tau_{\text{tol}} = 10^{-9}$) | Swap accepted only if $\Delta \mathrm{TD} < -\tau_{\text{tol}} \max(1, \mathrm{TD}(M))$ |

### 0.2 Asymmetric Dissimilarity Convention

In the weighted objective $\mathrm{TD}(M) = \sum_{o=1}^n w_o \min_{m \in M} d(x_o, m)$, dissimilarity is **strictly directed from object $x_o$ to candidate/medoid $x_c$**, i.e., $D_{oc} = d(x_o, x_c)$:
1. Evaluating a candidate medoid $x_c$ across all objects reads **column** $\mathbf{D}[:, c]$, never row $\mathbf{D}[c, :]$.
2. Packed lower-triangular storage ($\frac{n(n-1)}{2}$ entries) is **invalid** whenever $\mathbf{D} \neq \mathbf{D}^\top$ and may only be enabled for structurally symmetric metrics.
3. Any intra-cluster 1-medoid subroutine on cluster $C_i$ minimizes $\sum_{o \in C_i} w_o d(x_o, x_c)$ (cost from cluster members *to* candidate $x_c$).

### 0.3 Metric vs. Non-Metric Taxonomy (Aligned with `PROJECT.md` `MetricSpec`)

A dissimilarity $d : X \times X \to \mathbb{R}$ is a **metric** if it satisfies:
- **(M1) Non-negativity**: $d(x,y) \ge 0$;
- **(M2) Identity of indiscernibles**: $d(x,y) = 0 \iff x = y$ (relaxing M2 to reflexivity $d(x,x) = 0$ defines a **pseudometric**, which preserves all triangle-inequality pruning bounds even when $X$ contains duplicate points);
- **(M3) Symmetry**: $d(x,y) = d(y,x)$;
- **(M4) Triangle inequality**: $d(x,z) \le d(x,y) + d(y,z)$.

| Dissimilarity | `MetricSpec` Name | `is_metric` | Axiom Verification / Explicit Violation Counterexample |
|---|---|---|---|
| Euclidean $\ell_2$: $\|x - y\|_2$ | `"euclidean"` | `True` | Satisfies M1–M4 (pseudometric on duplicate rows). |
| Manhattan $\ell_1$: $\|x - y\|_1$ | `"manhattan"` | `True` | Satisfies M1–M4. |
| Chebyshev $\ell_\infty$: $\|x - y\|_\infty$ | `"chebyshev"` | `True` | Satisfies M1–M4. |
| Squared Euclidean $\ell_2^2$: $\|x - y\|_2^2$ | `"sqeuclidean"` | **`False`** | Violates M4: for $x=0, y=1, z=2 \in \mathbb{R}$, $d(0,2) = 4 > 1 + 1 = d(0,1) + d(1,2)$. |
| Cosine dissimilarity: $1 - \frac{x^\top y}{\|x\|_2 \|y\|_2}$ | `"cosine"` | **`False`** | Violates M4: unit vectors at $0^\circ, 45^\circ, 90^\circ$ give $d(0^\circ, 90^\circ) = 1 > (1 - \frac{\sqrt{2}}{2}) + (1 - \frac{\sqrt{2}}{2}) \approx 0.5858$. Deterministic zero-norm extension sets $d_{\cos}(0, 0) = 0$ and $d_{\cos}(0, u) = d_{\cos}(u, 0) = 1$ ($\|u\|_2 > 0$). *(Note: $\sqrt{d_{\cos}}$ is a pseudometric on $\mathbb{R}^d$ and a metric on $S^{d-1} \cup \{0\}$ by Theorem 1 of `docs/BREAKTHROUGH_THEORY.md`.)* |
| Dynamic Time Warping (DTW) | (`"precomputed"`) | **`False`** | Violates M4: $a=[0,0,1], b=[0,0,2], c=[0,2,2] \implies \mathrm{DTW}(a,c) = 2 > 1 + 0 = \mathrm{DTW}(a,b) + \mathrm{DTW}(b,c)$. |
| KL Divergence / Jensen–Shannon (JSD) | (`"precomputed"`) | **`False`** | KL violates M3 (asymmetric), M4, and can be $+\infty$. JSD is symmetric in $[0,\ln 2]$ but violates M4 (only $\sqrt{\mathrm{JSD}}$ is a metric). |
| Arbitrary Matrix $\mathbf{D}$ | `"precomputed"` | **`False`** (unless `is_metric=True`) | **Mandatory Invariant**: Triangle-inequality pruning (`trimed`, Elkan/Hamerly, spatial trees) MUST raise `ValueError` or bypass unless `is_metric=True`. |

### 0.4 Universal Edge Cases

1. **Invalid inputs & deterministic zero-norm `"cosine"`**: $k \le 0$, $k > n$, $w_o < 0$, $W_{\text{tot}} \le 0$, or `NaN`/`Inf` in $X$, $\mathbf{D}$, or $w$ must raise `ValueError`. Under `"cosine"`, zero-norm rows $\|x_o\|_2 = 0$ are handled deterministically without `NaN`s via $d_{\cos}(0, 0) = 0$ and $d_{\cos}(0, u) = d_{\cos}(u, 0) = 1$ ($\|u\|_2 > 0$), preserving M1, reflexivity, M3, and the Theorem 1 $p=2$ pseudometric lift.
2. **$k = 1$**: $d_2(o)$ is undefined ($+\infty$). Bypass SWAP loops and compute the exact weighted 1-medoid $\arg\min_{c \in \{1..n\}} \sum_{o=1}^n w_o d(x_o, x_c)$ (via `trimed` for certified metrics or tiled scan).
3. **$k = n$**: Return `medoid_indices = [0, ..., n-1]`, `labels = [0, ..., n-1]`, and $\mathrm{TD}(M) = \sum_{o=1}^n w_o d(x_o, x_o)$ ($= 0$ for reflexive $d$) in $O(n)$ time.
4. **$k = n - 1$**: Only $n$ feasible subsets $M_r = \{1..n\} \setminus \{r\}$ exist. When $d(x_o, x_o) = 0$, $\mathrm{TD}(M_r) = w_r \min_{m \neq r} d(x_r, m)$, yielding the **exact global optimum** in $O(n^2 c_d)$ ($O(n^2)$ entry reads even if $\mathbf{D}$ is cached, scanning the $n-1$ columns $m \neq r$ for each of the $n$ excluded indices $r$) without iterative swaps.
5. **Duplicate points ($u = |\text{unique}(X)| < n$)**:
   - If $u \le k$: select one index per unique point plus arbitrary remaining distinct indices to reach $k$, achieving $\mathrm{TD} = 0$ globally (for reflexive $d$).
   - If $u > k$: deduplicate identical feature vectors into $(\tilde{X}, \tilde{w})$ of size $u$ with summed weights $\tilde{w}_r = \sum_{x_o = \tilde{x}_r} w_o$. Because $\mathrm{TD}_{\tilde{X}, \tilde{w}}(M) \equiv \mathrm{TD}_{X, w}(M)$ identically, this shrinks $O(n^2)$ work to $O(u^2)$ and eliminates zero-cost swap cycling.

---

## 1. Strategy Family 1 — Exact Local Search & Alternating Updates

### 1.1 Classic PAM (BUILD + SWAP) — Kaufman & Rousseeuw (1987, 1990)

- **(a) Mathematical Formulation (Weighted)**:
  - **BUILD**: Set $M_0 = \emptyset$. For $j = 1$, choose the global weighted 1-medoid:
    $$m_1 = \arg\min_{c \in \{1..n\}} \sum_{o=1}^n w_o d(x_o, x_c), \qquad D_o^{(1)} = d(x_o, m_1).$$
    For $j = 2, \dots, k$, select the candidate maximizing total distance reduction:
    $$m_j = \arg\max_{c \in \{1..n\} \setminus M_{j-1}} \sum_{o=1}^n w_o \max\!\big(0,\; D_o^{(j-1)} - d(x_o, x_c)\big), \qquad D_o^{(j)} = \min\!\big(D_o^{(j-1)}, d(x_o, m_j)\big).$$
  - **SWAP**: Maintain $(n_1(o), n_2(o), d_1(o), d_2(o))$ for all $o \in \{1..n\}$ ($k \ge 2$). Iteratively evaluate all $k(n-k)$ pairs $(m_i, x_c) \in M \times (\{1..n\} \setminus M)$:
    $$\Delta \mathrm{TD}(m_i, x_c) = \sum_{o:\, n_1(o) \neq i} w_o \min\!\big(0,\; d(x_o, x_c) - d_1(o)\big) + \sum_{o:\, n_1(o) = i} w_o \Big(\min\!\big(d(x_o, x_c), d_2(o)\big) - d_1(o)\Big).$$
    While $\min_{i, c} \Delta \mathrm{TD}(m_i, x_c) < -\tau_{\text{tol}} \max(1, \mathrm{TD}(M))$, apply the single steepest swap $M \leftarrow (M \setminus \{m_{i^*}\}) \cup \{x_{c^*}\}$ and update $(n_1, n_2, d_1, d_2)$.
- **(b) Explicit Assumptions**: Arbitrary non-negative dissimilarity $d$ (requires neither metricity, symmetry, nor coordinate space).
- **(c) Asymptotic Time & Space Complexity**:
  - **BUILD**: $O(k n^2 c_d)$ time ($k$ passes over all $n$ candidates against $n$ objects).
  - **SWAP**: Without $(d_1, d_2)$ caching, $O(k^2 (n-k) n c_d)$ per iteration. With cached $(n_1, n_2, d_1, d_2)$, evaluating all $k(n-k)$ pairs takes $O(k (n-k) n c_d)$ per iteration ($= O(k n^2 c_d)$ for $k \ll n$). Post-swap $(d_1, d_2)$ refresh costs $O(nk c_d)$ worst-case and $O(n c_d)$ expected on balanced clusters (see §1.2). Over $T_{\text{swap}}$ iterations: $O((k n^2 + T_{\text{swap}} k(n-k)n) c_d)$.
  - **Space**: $O(n^2)$ if $\mathbf{D}$ is materialized; $O(n + nd)$ if evaluated on-the-fly.
- **(d) Objective Quality Guarantees / Trade-offs**:
  - **BUILD Alone (Submodular Gain vs. Unbounded $\Omega(n)$ $\mathrm{TD}$ Ratio)**: Defining $f(M) = \sum_{o=1}^n w_o (D_{\max} - \min_{m \in M} d(x_o, m))$ gives a monotone submodular function, so greedy BUILD achieves a $(1 - 1/e)$ approximation on the *gain* $f(M)$, which only implies $\mathrm{TD}(M_{\text{BUILD}}) \le \frac{1}{e} W_{\text{tot}} D_{\max} + (1 - \frac{1}{e})\mathrm{OPT}_k$. On $\mathrm{TD}(M)$ itself, BUILD has an **unbounded $\Omega(n)$ worst-case approximation ratio** even in 1D Euclidean space.
    *Proof by Counterexample*: For $k=2$, place $m \ge 2$ points at $x=0$, $m$ points at $x=2L$, and $1$ bridge point at $x=L$ ($n = 2m + 1$, $w_o = 1$). At step $j=1$: $\mathrm{TD}(\{0\}) = \mathrm{TD}(\{2L\}) = 2mL + L = (2m+1)L$, whereas $\mathrm{TD}(\{L\}) = 2mL < (2m+1)L$, so BUILD deterministically selects $m_1 = L$. At step $j=2$, BUILD selects $m_2 \in \{0, 2L\}$, giving $\mathrm{TD}(M_{\text{BUILD}}) = mL$, whereas $\mathrm{OPT}_2 = \{0, 2L\}$ achieves $\mathrm{TD}(\mathrm{OPT}_2) = L$. Thus $\mathrm{TD}(M_{\text{BUILD}}) / \mathrm{OPT}_2 = m = \frac{n-1}{2} = \Omega(n)$.
  - **SWAP Local Optimum**: By **Arya et al. (2004)**, in any **metric** space (extending to weighted metrics via point-replication / weighted coupling), every PAM $1$-swap local optimum satisfies $\mathrm{TD}(M_{\text{1-swap}}) \le (3 + 2/1)\,\mathrm{OPT}_k = 5\,\mathrm{OPT}_k$ (tight). On non-metric dissimilarities, no global approximation ratio holds.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **$O(k)$ swap multiplier**: Recomputing $\Delta\mathrm{TD}$ separately for every medoid $m_i$ makes SWAP $\Theta(k)$ slower than FastPAM1 ($> 50\times$ at $k=50$).
  - **$O(n^2)$ memory wall**: Materializing $\mathbf{D}$ requires $4n^2$ bytes in `float32` ($10\text{ GB}$ at $n = 50\text{k}$, $40\text{ GB}$ OOM at $n = 100\text{k}$).
  - **Edge cases**: $k=1$ leaves $d_2(o)$ undefined; floating-point noise can cause infinite cycling without relative $\tau_{\text{tol}}$.

### 1.2 FastPAM1, FastPAM2, FasterPAM, LAB, & Batched-FasterPAM (Schubert & Rousseeuw 2019, 2021)

- **(a) Mathematical Formulation & Weighted Algebraic Equivalence Proof**:
  Fix $M$ and cached $(n_1(o), n_2(o), d_1(o), d_2(o))$ for $o = 1, \dots, n$ ($k \ge 2$). Precompute the $k$ **weighted removal losses** once per state in $O(n)$:
  $$\Delta \mathrm{TD}^{-m_i} := \sum_{o:\, n_1(o) = i} w_o \big(d_2(o) - d_1(o)\big) \ge 0, \qquad i = 1, \dots, k.$$
  For any candidate $x_c \in \{1..n\} \setminus M$, let $d_{oc} := d(x_o, x_c)$ and define the $i$-independent **shared addition gain**:
  $$d_{xc} := \sum_{o=1}^n w_o \min\!\big(0,\; d_{oc} - d_1(o)\big) \le 0.$$
  Adding and subtracting $\sum_{o: n_1(o) = i} w_o \min(0, d_{oc} - d_1(o))$ in Classic PAM's exact $\Delta \mathrm{TD}(m_i, x_c)$ gives:
  $$\Delta \mathrm{TD}(m_i, x_c) = d_{xc} + \sum_{o:\, n_1(o) = i} w_o \Big[\min(d_{oc}, d_2(o)) - d_1(o) - \min(0, d_{oc} - d_1(o))\Big].$$
  Evaluating the inner bracket $B_o$ across the three ordered regimes of $d_{oc}$ (using $d_1(o) \le d_2(o)$):
  1. $d_{oc} < d_1(o)$: $B_o = (d_{oc} - d_1(o)) - (d_{oc} - d_1(o)) = 0 = (d_2(o) - d_1(o)) + (d_1(o) - d_2(o))$.
  2. $d_1(o) \le d_{oc} < d_2(o)$: $B_o = (d_{oc} - d_1(o)) - 0 = (d_2(o) - d_1(o)) + (d_{oc} - d_2(o))$.
  3. $d_{oc} \ge d_2(o)$: $B_o = (d_2(o) - d_1(o)) - 0 = d_2(o) - d_1(o)$.

  Consequently, initializing $\Delta \mathrm{TD}[i] \leftarrow \Delta \mathrm{TD}^{-m_i}$ ($i = 1, \dots, k$) and $d_{xc} \leftarrow 0$, and scanning $o = 1, \dots, n$ once:
  - if $d_{oc} < d_1(o)$: $d_{xc} \mathrel{+}= w_o(d_{oc} - d_1(o))$; $\Delta \mathrm{TD}[n_1(o)] \mathrel{+}= w_o(d_1(o) - d_2(o))$;
  - else if $d_{oc} < d_2(o)$: $\Delta \mathrm{TD}[n_1(o)] \mathrel{+}= w_o(d_{oc} - d_2(o))$;
  yields $\Delta \mathrm{TD}(m_i, x_c) = \Delta \mathrm{TD}[i] + d_{xc}$ **identically** to Classic PAM for all $i \in \{1, \dots, k\}$ simultaneously in $O(n + k)$ arithmetic!

  **Algorithmic Variants**:
  - **FastPAM1**: Evaluates all $n-k$ candidates $x_c \notin M$ per iteration and executes the globally steepest improving swap $(m_{i^*}, x_{c^*})$.
  - **FastPAM2**: Evaluates all $n-k$ candidates once per sweep, records the best candidate $x_c^*(i)$ for each medoid $m_i$, applies the best swap, and greedily re-evaluates/applies remaining cached $(m_i, x_c^*(i))$ pairs in $O(n c_d)$ each while still improving (up to $k$ swaps per sweep).
  - **FasterPAM**: **Eager (first-improvement)** swapping — iterates over shuffled/cyclic $x_c \notin M$, evaluates $\Delta \mathrm{TD}(\cdot, x_c)$ in $O(n c_d)$, and immediately swaps $(m_{i^*}, x_c)$ whenever $\min_i \Delta \mathrm{TD}(m_i, x_c) < -\tau_{\text{tol}} \max(1, \mathrm{TD}(M))$, refreshing $(n_1, n_2, d_1, d_2)$ on the fly.
  - **Batched-FasterPAM** (`batch_size` $= b$, e.g., $64$–$256$): Evaluates a mini-batch $B_r \subset \{1..n\} \setminus M$ of $b$ candidates in parallel via tiled GEMM/SIMD, applies the single best improving swap in $B_r$ (if $< -\tau_{\text{tol}} \max(1, \mathrm{TD}(M))$), and refreshes $(n_1, n_2, d_1, d_2)$. Recovers FasterPAM at $b = 1$ and FastPAM1 at $b = n - k$.
  - **LAB (Linear Approximative BUILD)**: At each BUILD step $j = 1, \dots, k$, draws a fresh subsample $S_j \subset \{1..n\}$ of size $s_{\text{LAB}} = \min(n, 10 + \lceil \sqrt{n/k} \rceil)$ (or $10 + \lceil\sqrt{n}\rceil$) and executes greedy BUILD restricted to $S_j$ (tracking $D_o^{(j)}$ on $S_j$ against $M_{j-1}$).
- **(b) Explicit Assumptions**: Arbitrary non-negative dissimilarity $d$ (no metricity, symmetry, or coordinate space required).
- **(c) Asymptotic Time & Space Complexity**:
  - **$(d_1, d_2)$ Cache Rebuild on Swap $(m_i \to x_c)$**: Storing $n_2(o)$ alongside $n_1(o)$, any point with $n_1(o) \neq i$ and $n_2(o) \neq i$ updates $(n_1, n_2, d_1, d_2)$ in $O(1)$ using $d(x_o, x_c)$. Only points with $n_1(o) = i$ or $n_2(o) = i$ lost a top-2 medoid and must rescan all $k$ medoids ($O(k c_d)$ each). **Worst case**: $O(n k c_d)$ when $m_i$ is a hub owning/second-owning $\Theta(n)$ points. **Expected (balanced clusters)**: $\mathbb{P}(n_1(o) = i \text{ or } n_2(o) = i) \approx 2/k \implies \frac{2n}{k} \cdot k c_d = O(n c_d)$.
  - **FastPAM1**: $O(((n-k)n + nk) c_d)$ per iteration ($= O(n^2 c_d)$ for $k \le n/2$); eliminates the $O(k)$ factor of Classic PAM.
  - **FastPAM2**: $O((n^2 + kn) c_d)$ per sweep (amortizing up to $k$ swaps).
  - **FasterPAM**: Empirical **$O(n^2 c_d)$ total** ($1$–$3\times$ passes over $\{1..n\} \setminus M$, dominated by the final no-improvement verification pass).
  - **Batched-FasterPAM**: $O((nb + nk) c_d)$ per improving batch + $O(n^2 c_d)$ final verification pass; saturates BLAS-3 GEMM and GPU Tensor/FP32 cores.
  - **LAB**: $O((k s_{\text{LAB}}^2 + k^2 s_{\text{LAB}}) c_d)$. For $s_{\text{LAB}} = \Theta(\sqrt{n/k})$, this is $O((n + k^{3/2} n^{1/2}) c_d)$ (sub-quadratic for $k \ll n$).
  - **Space**: $O(n^2)$ if $\mathbf{D}$ cached; $O(n + k + nd)$ (plus $O(b m_{\text{blk}})$ tile buffer) when computed on-the-fly.
- **(d) Objective Quality Guarantees / Trade-offs**:
  - **FastPAM1**: Exact **bit-identical** swap trajectory to Classic PAM (under matching tie-breaking) and certified PAM $1$-swap local optimum ($\le 5\,\mathrm{OPT}_k$ in metric spaces).
  - **FastPAM2 / FasterPAM / Batched-FasterPAM**: Exact PAM $1$-swap local optimum ($\le 5\,\mathrm{OPT}_k$ in metric spaces); eager/batched swap ordering may land in a different $1$-swap local optimum than steepest-descent PAM.
  - **LAB**: Randomized initialization heuristic that can miss small distant clusters; subsequent `FasterPAM` / `Batched-FasterPAM` swaps restore $1$-swap local optimality.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Parallelism starvation ($b = 1$)**: Pure FasterPAM mutates $(n_1, n_2, d_1, d_2)$ after each individual candidate evaluation, forcing memory-bound GEMV rather than compute-bound GEMM; `Batched-FasterPAM` ($b = 64$) restores BLAS-3/SIMD parallelism.
  - **Floating-point accumulation cancellation**: In Regime 1 ($d_{oc} < d_1(o)$), adding $w_o(d_2 - d_1)$ in $\Delta\mathrm{TD}^{-m_i}$ and subtracting $w_o(d_2 - d_1)$ in $\Delta\mathrm{TD}[n_1(o)]$ leaves $O(\epsilon_{\text{mach}} w_o d_2)$ residue if accumulated in `float32`, causing spurious negative swaps and cycling. **Mitigation**: Accumulate $\Delta\mathrm{TD}$ and $\mathrm{TD}$ in `float64` even when distances are `float32`, and gate swaps with relative tolerance $-\tau_{\text{tol}} \max(1, \mathrm{TD}(M))$.
  - **L1d cache thrashing at large $k$**: Scatter increments `DeltaTD[n1(o)] += ...` fit inside a 48 KB L1d cache only up to $k \le 6{,}144$ (`float64`); above that, L2/L3 cache misses degrade inner-loop throughput.
  - **Edge cases**: Must route $k=1, k=n-1, k=n$, duplicates, and invalid weights in Regime 0 before entering FastPAM.

### 1.3 Park & Jun (2009) Alternating Medoid Update ($k$-Means-Style)

- **(a) Mathematical Formulation (Weighted & Asymmetric-Consistent)**:
  - **PJ Initialization**: Rank each candidate $i \in \{1..n\}$ by row-normalized centrality score (directed from objects $x_o$ to candidate $x_i$):
    $$v_i = \sum_{o=1}^n \frac{w_o d(x_o, x_i)}{\sum_{l=1}^n d(x_o, x_l)}$$
    (setting any term with $\sum_l d(x_o, x_l) = 0$ to $0$), and select the $k$ points with smallest $v_i$.
  - **Alternating Loop**: Repeat until $M^{(t+1)} = M^{(t)}$:
    1. *Assignment*: $C_i \leftarrow \{o \in \{1..n\} : i = \arg\min_{r \in \{1..k\}} d(x_o, m_r)\}$ for $i=1,\dots,k$.
    2. *Intra-cluster 1-medoid update*: $m_i^{\text{new}} \leftarrow \arg\min_{c \in C_i} \sum_{o \in C_i} w_o d(x_o, x_c)$ for $i=1,\dots,k$.
- **(b) Explicit Assumptions**: Arbitrary non-negative dissimilarity $d$ (quadratic intra-cluster update unless metric `trimed` is used).
- **(c) Asymptotic Time & Space Complexity**:
  - **Init**: $O(n^2 c_d)$ to compute all $v_i$ (already quadratic).
  - **Per Iteration**: $O(n k c_d)$ assignment + $O(\sum_{i=1}^k n_i^2 c_d)$ update ($O(n^2 c_d / k)$ if clusters are balanced, **$O(n^2 c_d)$ worst-case** if one cluster holds $\Theta(n)$ points).
  - **Space**: $O(n^2)$ if $\mathbf{D}$ cached, or $O(n + nd)$ on-the-fly.
- **(d) Objective Quality Guarantees — Strict Hierarchy Theorem & Unbounded Trap Proof**:
  - **Theorem**: Under consistent assignment tie-breaking, $\text{Optima}_{\text{PAM 1-swap}} \subsetneq \text{Optima}_{\text{PJ}}$.
    - *Proof of $\subseteq$*: Suppose $M$ is not a PJ fixed point. Then there exist $i \in \{1..k\}$ and $x_c \in C_i$ such that $\sum_{o \in C_i} w_o d(x_o, x_c) < \sum_{o \in C_i} w_o d(x_o, m_i)$. For $M' = (M \setminus \{m_i\}) \cup \{x_c\}$, every $o \notin C_i$ retains $m_{n_1(o)} \in M'$ so $\min_{m \in M'} d(x_o, m) \le d(x_o, m_{n_1(o)})$, while every $o \in C_i$ satisfies $\min_{m \in M'} d(x_o, m) \le d(x_o, x_c)$. Summing over $o$ yields $\mathrm{TD}(M') < \mathrm{TD}(M)$, proving $M$ is not a PAM $1$-swap optimum (valid for arbitrary asymmetric non-metric $d$).
    - *Proof of Strictness ($\neq$) & Unbounded Approximation Ratio in 1D Euclidean Space*: Let $k=2$ and $n = 2m + 2$ ($m \ge 3$) distinct unweighted points in $\mathbb{R}$: $m$ points in $[0, \eta]$ ($\eta = 10^{-3}$), $m$ points in $[1, 1+\eta]$, and $2$ distant points at $\{L, L+\eta\}$ ($L \gg m$). Let $M = \{m_1, m_2\}$ with $m_1 \in [0, \eta]$ and $m_2 \in [1, 1+\eta]$. Cluster $C_1$ captures the $m$ points near $0$, while $C_2$ captures the $m$ points near $1$ **and** $\{L, L+\eta\}$. Inside $C_2$, any candidate $x_c \in [1, 1+\eta]$ has intra-cluster cost $\le m\eta + 2L$, whereas $x_c \in \{L, L+\eta\}$ has cost $\ge m(L - 1 - \eta) + \eta > m\eta + 2L$ for $m \ge 3, L \gg m$. Thus $M$ is a **strict PJ fixed point** with $\mathrm{TD}_{\text{PJ}} \ge 2L - 2$, while a single PAM swap $(m_2 \to L)$ yields $\mathrm{OPT}_2 \le m + (m+1)\eta$. Hence $\mathrm{TD}_{\text{PJ}} / \mathrm{OPT}_2 \ge \frac{2L - 2}{m + (m+1)\eta} \xrightarrow{L \to \infty} \infty$.
    - *Concrete $n=8, k=2$ Numerical Counterexample*: On $X = [0.0, 0.001, 0.002, 1.0, 1.001, 1.002, 10^6, 10^6 + 0.001]$ (0-indexed), initializing at $M = \{0, 3\}$ ($\mathrm{TD} = 1{,}999{,}998.0070$) or via PJ $v_i$-init $\{3, 4\}$ converges in $1$ PJ iteration to the strict PJ fixed point $M_{\text{PJ}}^* = \{1, 5\}$ (`[0.001, 1.002]`) with $\mathrm{TD}_{\text{PJ}}^* = 1{,}999{,}998.0020$, whereas the true global optimum is $\mathrm{OPT}_2 = 3.0010$ at $\{2, 6\}$ / $\{2, 7\}$ / $\{3, 6\}$ / $\{3, 7\}$ (**$666{,}443.9\times$ worse!**; note $3.0070$ is $\mathrm{TD}(\{0, 6\})$ after one swap from $\{0, 3\}$).
  - **Mode-Collapse Flaw of PJ $v_i$ Initialization**: On the same $n=8, k=2$ instance, $v_i \approx 0.333335$ for all six points in $[0, 1.002]$ while $v_i \approx 2.999995$ for both points at $10^6$, so PJ's $v_i$ ranking deterministically places **all $k$ initial medoids (`{3, 4}`) inside the single dense cluster** and converges in $1$ step to the strict PJ fixed point $\{1, 5\}$.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**: Unbounded approximation ratio; $v_i$ mode collapse; $O(n^2)$ init and $O(\sum n_i^2)$ update without metric pruning. Usable only as a baseline or warm-start followed by PAM/bandit swaps.

---

## 2. Strategy Family 2 — Metric-Space & Triangle-Inequality / Tree Pruning

**Mandatory Global Assumption for All Family 2 Strategies**: $d$ MUST be a **symmetric metric / pseudometric** satisfying (M1), reflexivity, (M3) symmetry $d(x,y) = d(y,x)$, and (M4) triangle inequality $d(x,z) \le d(x,y) + d(y,z)$. Applying any Family 2 bound when `is_metric=False` silently corrupts medoid selection.

### 2.1 `trimed` Exact Intra-Cluster 1-Medoid (Newling & Fleuret, AISTATS 2017)

- **(a) Mathematical Formulation (Weighted Extension)**:
  Given cluster $C \subseteq \{1..n\}$ of cardinality $m = |C|$ and total weight $W_C = \sum_{y \in C} w_y > 0$, find $x^* = \arg\min_{x \in C} E(x)$ where $E(x) := \sum_{y \in C} w_y d(x, y)$.
  For any evaluated pivot $p \in C$ with exact energy $E(p)$ (computed in $O(m c_d)$), symmetry and the triangle inequality give for every $x, y \in C$:
  $$d(p, y) - d(x, p) \le d(x, y) \quad \text{and} \quad d(x, p) - d(p, y) \le d(x, y) \implies d(x, y) \ge \big|d(x, p) - d(p, y)\big|.$$
  Multiplying by $w_y \ge 0$ and summing over $y \in C$ yields two nested lower bounds on $E(x)$:
  $$E(x) \ge \sum_{y \in C} w_y \big|d(x, p) - d(p, y)\big| \ge \left|\sum_{y \in C} w_y \big(d(x, p) - d(p, y)\big)\right| = \big|W_C \cdot d(x, p) - E(p)\big|.$$
  Maintain lower bound $l(x)$ for each candidate $x \in C$:
  - **Fast $O(1)$ scalar update per candidate**: $l(x) \leftarrow \max\big(l(x), |E(p) - W_C \cdot d(x, p)|\big)$ (equivalent to pruning the exclusion ball $d(x, p) < \frac{E(p) - E_{\text{best}}}{W_C}$ and outer shell $d(x, p) > \frac{E(p) + E_{\text{best}}}{W_C}$).
  - **Tight $O(\log m)$ prefix-sum update**: Sort $\{d(p, y)\}_{y \in C}$ once in $O(m \log m)$ with prefix sums of $w_y$ and $w_y d(p, y)$; for any surviving $x$, binary search $d(x, p)$ in the sorted array to evaluate $\sum_y w_y |d(x, p) - d(p, y)|$ in $O(\log m)$ without computing $m$ pairwise distances.
  Any candidate $x$ with $l(x) \ge E_{\text{best}}$ is **provably suboptimal** and pruned; the next pivot is chosen as the unpruned candidate with smallest $l(x)$.
- **(b) Explicit Assumptions**: Strict symmetric metric/pseudometric (`is_metric=True`); low intrinsic dimension $d_{\text{eff}}$ for sub-quadratic runtime.
- **(c) Asymptotic Time & Space Complexity**:
  - **Time**: Each unpruned pivot evaluates $E(p)$ in $O(m c_d)$ and updates bounds in $O(m)$ (or $O(m \log m)$ with tight prefix sums). Under Newling & Fleuret's low-dimensional bounded-density regime ($d_{\text{eff}} \ge 2$), $O(m^{1/2})$ pivots survive pruning, giving **$O(m^{3/2} c_d)$ expected time** (and $O(m)$ weighted median in 1D). Across $k$ balanced clusters of size $m = n/k$, total time is $O(n^{3/2} k^{-1/2} c_d)$. **Worst case**: **$O(m^2 c_d)$** (e.g., an equidistant unit simplex where $d(x,y) = 1\;\forall x \neq y$, giving $E(p) = W_C - w_p \implies \frac{E(p) - E_{\text{best}}}{W_C} = 0$ and zero pruning).
  - **Space**: $O(m)$ auxiliary ($l(x)$ and $d(p, \cdot)$ buffers), zero $m \times m$ matrix.
- **(d) Objective Quality Guarantees / Trade-offs**: **Exact 1-medoid** of $C$ (zero approximation error) whenever metric axioms hold. Note that `trimed` optimizes only within a fixed cluster $C$; used inside Park & Jun without cross-cluster SWAPs, it still inherits PJ's unbounded cross-cluster trap (§1.3).
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Silent corruption on non-metrics**: Fails on `sqeuclidean`, `cosine`, DTW, or asymmetric $\mathbf{D}$; MUST enforce `if not is_metric: raise ValueError`.
  - **High-$d$ / equidistant collapse**: Degrades to $O(m^2 c_d)$ for $d_{\text{eff}} \gtrsim 15\text{--}20$ due to distance concentration.
  - **Edge cases**: Empty or zero-weight cluster ($W_C = 0$) must raise `ValueError`; single-point cluster ($m=1$) returns $(0, 0.0)$ in $O(1)$.

### 2.2 Elkan (2003) & Hamerly (2010) Assignment Bounds (Adapted to $k$-Medoids)

- **(a) Mathematical Formulation**:
  Let $\Delta^{\text{shift}}_i = d(m_i^{(t)}, m_i^{(t+1)})$ be the shift of medoid $m_i$ between iterations. Maintain upper bound $u(o) \ge d_1(o)$ and either $k$ lower bounds $l(o, i) \le d(x_o, m_i)$ (Elkan) or a single second-nearest lower bound $l(o) \le d_2(o)$ (Hamerly).
  - **Bound update**: $u(o) \leftarrow u(o) + \Delta^{\text{shift}}_{n_1(o)}$; Elkan sets $l(o, i) \leftarrow \max(0, l(o, i) - \Delta^{\text{shift}}_i)$; Hamerly sets $l(o) \leftarrow \max(0, l(o) - \max_{j \neq n_1(o)} \Delta^{\text{shift}}_j)$.
  - **Inter-medoid pruning**: Define $s(i) = \frac{1}{2} \min_{j \neq i} d(m_i, m_j)$. If $u(o) \le s(n_1(o))$ (or Hamerly $u(o) \le \max(l(o), s(n_1(o)))$), then for all $j \neq n_1(o)$, $d(x_o, m_j) \ge d(m_{n_1(o)}, m_j) - u(o) \ge u(o)$, skipping all $k-1$ distance checks. In Elkan, individual checks $j$ are also skipped if $u(o) \le l(o, j)$ or $u(o) \le \frac{1}{2} d(m_{n_1(o)}, m_j)$.
- **(b) Explicit Assumptions**: Symmetric metric $d$ (`is_metric=True`) and small medoid shifts $\Delta^{\text{shift}}_i$ across iterations.
- **(c) Asymptotic Time & Space Complexity**:
  - **Time**: $O(k^2 c_d + n)$ best-case per assignment pass (after medoid pairwise table); $O(n k c_d)$ worst-case.
  - **Space**: $O(nk + k^2)$ for Elkan; $O(n + k^2)$ for Hamerly.
- **(d) Objective Quality Guarantees / Trade-offs**: Exact Voronoi cluster assignment (bit-identical to $O(nk)$ assignment).
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**: Invalid on `sqeuclidean` and `cosine`; collapses in high $d$; **misses the primary bottleneck** because cluster assignment is already $O(nk c_d)$, whereas PAM SWAP / 1-medoid update is $O(n^2 c_d)$ or $O(n^{3/2} c_d)$.

### 2.3 Spatial Trees (Ball Tree / VP-Tree / Cover Tree) for Exact PAM SWAPs

- **(a) Mathematical Formulation & Critical Subtree Pruning Condition**:
  - **Point-wise FastPAM1 lower bound**: For any $x_c \notin M$, $d(x_o, x_c) \ge d(x_c, m_{n_1(o)}) - d_1(o)$ yields the $O(k)$-distance bound on shared gain:
    $$w_o \min\!\big(0,\; d(x_o, x_c) - d_1(o)\big) \ge w_o \min\!\big(0,\; d(x_c, m_{n_1(o)}) - 2 d_1(o)\big).$$
  - **Tree-node pruning**: Let $B \subseteq \{1..n\}$ be a metric subtree/ball with pivot $p_B$, radius $r_B = \max_{o \in B} d(x_o, p_B)$, and cached node maxima:
    $$d_1^{\max}(B) = \max_{o \in B} d_1(o), \qquad d_2^{\max}(B) = \max_{o \in B} d_2(o)$$
    (note: $d_2^{\max}(B)$ corresponds to $d_s^{\max}(B)$ in Schubert & Rousseeuw 2021).
    1. *Insufficient condition $d(x_c, p_B) - r_B \ge d_1^{\max}(B)$*: By the triangle inequality, $d(x_o, x_c) \ge d(x_c, p_B) - r_B \ge d_1^{\max}(B) \ge d_1(o)$ for all $o \in B$, which forces the shared gain $d_{xc}$ contribution from $B$ to be $0$. **Crucial Correction**: this **DOES NOT** allow pruning subtree $B$ in FastPAM1! Whenever $d_1(o) \le d(x_o, x_c) < d_2(o)$ for some $o \in B$, removing $m_{n_1(o)}$ triggers FastPAM1 Regime 2 ($\Delta \mathrm{TD}[n_1(o)] \mathrel{+}= w_o(d_{oc} - d_2(o)) < 0$). Pruning on $d_1^{\max}(B)$ silently misses improving swaps and corrupts exactness.
    2. **Exact Full-Subtree Pruning Condition** (valid across all $k$ medoids simultaneously):
       $$d(x_c, p_B) - r_B \ge d_2^{\max}(B) \implies \forall o \in B:\; d(x_o, x_c) \ge d_2(o) \ge d_1(o),$$
       guaranteeing that every $o \in B$ falls in FastPAM1 Regime 3 and contributes **exactly $0$** to both $d_{xc}$ and every $\Delta \mathrm{TD}[i]$, pruning the entire subtree $B$ in $O(1)$!
    3. Additionally, node-level lower bounds $\sum_{o \in B} w_o \min\big(0, \max(0, d(x_c, p_B) - r_B) - d_2(o)\big)$ allow early termination of candidate $x_c$ once $\min_i \Delta \mathrm{TD}_{\text{LB}}(m_i, x_c) \ge 0$ (FasterPAM) or $\ge \Delta \mathrm{TD}_{\text{best}}$ (FastPAM1).
- **(b) Explicit Assumptions**: Strict symmetric metric (`is_metric=True`) and low doubling dimension $D_{\text{doub}}$.
- **(c) Asymptotic Time & Space Complexity**:
  - **Build**: $O(n \log n \cdot c_d)$ ($2^{O(D_{\text{doub}})} n \log n \cdot c_d$ for Cover Trees).
  - **Query / SWAP**: Sub-quadratic in very low $D_{\text{doub}}$ ($d \lesssim 10$), degrading to $O(n c_d)$ per candidate ($O(n^2 c_d)$ per pass) when $d_{\text{eff}} \gtrsim 15\text{--}20$.
  - **Space**: $O(n)$ tree nodes + $O(nd)$ data.
- **(d) Objective Quality Guarantees / Trade-offs**: Exact PAM $1$-swap local optimum ($\le 5\,\mathrm{OPT}_k$ in metric spaces) when pruned via $d_2^{\max}(B)$.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Curse of dimensionality**: For $d_{\text{eff}} \gtrsim 15\text{--}20$, distance concentration drives $\frac{d_{\max} - d_{\min}}{d_{\min}} = O(d_{\text{eff}}^{-1/2}) \to 0$, so $d(x_c, p_B) - r_B < d_2^{\max}(B)$ almost everywhere and tree traversal visits $\Theta(n)$ nodes.
  - **Hardware pointer-chasing penalty**: Random memory traversal defeats SIMD vectorization and hardware prefetching, making high-$d$ spatial trees $5$–$20\times$ *slower* than linear tiled SGEMM/AVX2 scans.
  - **Non-metric corruption**: Invalid whenever `is_metric=False`.

---

## 3. Strategy Family 3 — Exact Global Optimization

### 3.1 Uncapacitated $k$-Median ($p$-Median) ILP Formulation (HiGHS / `scipy.optimize.milp`)

- **(a) Mathematical Formulation (Weighted, Arbitrary Dissimilarity)**:
  Introduce $n$ binary open-medoid variables $y_j \in \{0, 1\}$ ($j = 1, \dots, n$) and $n^2$ continuous assignment variables $x_{ij} \in [0, 1]$ ($i, j = 1, \dots, n$):
  $$\min_{x, y} \sum_{i=1}^n \sum_{j=1}^n \big(w_i d(x_i, x_j)\big) x_{ij}$$
  subject to:
  $$\sum_{j=1}^n x_{ij} = 1 \;\; (\forall i \in \{1..n\}), \qquad x_{ij} - y_j \le 0 \;\; (\forall i, j \in \{1..n\}), \qquad \sum_{j=1}^n y_j = k, \qquad y_j \in \{0,1\},\; 0 \le x_{ij} \le 1.$$
  *(Vertex Integrality Property)*: For any binary $y \in \{0,1\}^n$, the problem decouples across $i$; minimizing a linear objective over the simplex $\{x_{ij} : 0 \le x_{ij} \le y_j, \sum_j x_{ij} = 1\}$ attains optimality at an integral vertex $x_{ij^*} = 1$ with $j^* = \arg\min_{j: y_j = 1} d(x_i, x_j)$.
  - **Exact Sparse Dimensions for `scipy.optimize.milp` (HiGHS)**:
    - Variables: **$n^2 + n$** ($n^2$ continuous $x_{ij}$, $n$ binary $y_j$).
    - Constraints: **$n^2 + n + 1$** ($n$ assignment equalities, $n^2$ linking inequalities $x_{ij} - y_j \le 0$, $1$ cardinality equality $\sum_j y_j = k$).
    - Constraint matrix nonzeros: **$3n^2 + n$** ($n^2$ in assignment equalities, $2n^2$ in linking constraints, $n$ in cardinality constraint).
- **(b) Explicit Assumptions**: Arbitrary non-negative dissimilarity $d$ (requires full $n \times n$ matrix $\mathbf{D}$; no metric or symmetry assumptions).
- **(c) Asymptotic Time & Space Complexity**:
  - **Space**: $\Theta(n^2)$ variables, constraints, and sparse matrix entries.
  - **Time**: LP root relaxation requires $\Omega(n^3)$–$\Omega(n^4)$ simplex/interior-point time; Branch-and-Bound is exponential $O\!\left(\binom{n}{k}\right)$ in the worst case ($k$-median is NP-hard even in $\mathbb{R}^2$, Megiddo & Supowit 1984).
- **(d) Objective Quality Guarantees / Trade-offs**: **Certified Global Optimum ($\mathrm{OPT}_k$)** with zero optimality gap on termination. In metric spaces, the LP relaxation integrality gap is $\le 2.675$ (Byrka et al. 2017) and typically $< 1\%$ on structured real-world clusters.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Intractability ceiling**: At $n = 1{,}000$, $n^2 + n > 10^6$ variables/constraints exhausts LP solve budgets; practically bounded to small-$n$ verification ($n \le 300\text{--}500$).
  - **Duplicate symmetry**: Identical points create $\binom{\text{mult}}{r}$ symmetric Branch-and-Bound branches unless deduplicated into $(u, \tilde{w})$ first.
  - **Zero-weight ties**: When $w_i = 0$, the LP/MILP solver may output fractional $x_{ij}$ in `res.x`; `labels` must always be recomputed directly from $M = \{j : y_j = 1\}$.

### 3.2 Lagrangian Relaxation & Subgradient Dual Lower Bound (Cornuéjols, Fisher, & Nemhauser 1977)

- **(a) Mathematical Formulation (Weighted Derivation)**:
  Dualize the $n$ assignment constraints $\sum_{j=1}^n x_{ij} = 1$ with Lagrange multipliers $\lambda = (\lambda_1, \dots, \lambda_n) \in \mathbb{R}^n$:
  $$L(\lambda) = \min_{\substack{y \in \{0,1\}^n,\, \sum_j y_j = k \\ 0 \le x_{ij} \le y_j}} \left[\sum_{i=1}^n \sum_{j=1}^n w_i d(x_i, x_j) x_{ij} + \sum_{i=1}^n \lambda_i \left(1 - \sum_{j=1}^n x_{ij}\right)\right].$$
  For any fixed $y$, each row $i$ decouples and sets $x_{ij}^*(\lambda, y) = y_j$ if $w_i d(x_i, x_j) - \lambda_i < 0$ and $0$ otherwise, giving:
  $$L(\lambda) = \sum_{i=1}^n \lambda_i + \min_{\substack{y \in \{0,1\}^n \\ \sum_j y_j = k}} \sum_{j=1}^n c_j(\lambda) y_j, \qquad c_j(\lambda) := \sum_{i=1}^n \min\!\big(0,\; w_i d(x_i, x_j) - \lambda_i\big) \le 0.$$
  - **Exact $O(n)$ Closed-Form Inner Minimization**: Let $S_k(\lambda)$ be the $k$ indices $j$ with smallest (most negative) $c_j(\lambda)$, selected in $O(n)$ via quickselect (`np.argpartition`). Setting $y_j^*(\lambda) = \mathbb{I}[j \in S_k(\lambda)]$ yields:
    $$L(\lambda) = \sum_{i=1}^n \lambda_i + \sum_{j \in S_k(\lambda)} c_j(\lambda) \le \mathrm{OPT}_{\mathrm{LP}} \le \mathrm{OPT}_k.$$
  - **Polyak Subgradient Ascent**: At iterate $\lambda^{(t)}$, the supergradient component is $g_i^{(t)} = 1 - \sum_{j \in S_k(\lambda^{(t)})} \mathbb{I}[w_i d(x_i, x_j) < \lambda_i^{(t)}]$. Given the best primal upper bound $\mathrm{UB}$ (from `FasterPAM` and/or $\min_t \mathrm{TD}(S_k(\lambda^{(t)}))$), update:
    $$\lambda^{(t+1)} = \lambda^{(t)} + \alpha_t g^{(t)}, \qquad \alpha_t = \theta_t \frac{\max\!\big(0,\; \mathrm{UB} - L(\lambda^{(t)})\big)}{\|g^{(t)}\|_2^2},$$
    halving $\theta_t \in (0, 2]$ when $\mathrm{LB} = \max_{r \le t} L(\lambda^{(r)})$ plateaus, and stopping early if $g^{(t)} = 0$ (certifying $\mathrm{LB} = \mathrm{UB} = \mathrm{OPT}_k$).
- **(b) Explicit Assumptions**: Arbitrary non-negative dissimilarity $d$ (no metricity or symmetry required).
- **(c) Asymptotic Time & Space Complexity**:
  - **Time**: $O(T_{\text{sub}} n^2 c_d)$ ($O(n^2 c_d)$ to evaluate all $c_j(\lambda)$ and $O(n)$ for `argpartition`).
  - **Space**: $O(n^2)$ if $\mathbf{D}$ cached, or **$O(n)$** auxiliary space when $c_j(\lambda)$ is accumulated via tiled GEMM/SIMD on-the-fly.
- **(d) Objective Quality Guarantees / Trade-offs**: Produces a **certified dual lower bound** $\mathrm{LB} \le \mathrm{OPT}_k$ by weak duality, bounding any heuristic's optimality gap: $\mathrm{TD}(M) - \mathrm{OPT}_k \le \mathrm{TD}(M) - \mathrm{LB}$. At exact dual convergence, $\max_\lambda L(\lambda) = \mathrm{OPT}_{\mathrm{LP}}$ (by integrality of the decoupled inner problem).
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**: Subgradient zig-zagging on non-smooth $L(\lambda)$; non-zero LP–ILP integrality gap ($\mathrm{OPT}_{\mathrm{LP}} < \mathrm{OPT}_k$, up to $2.675\times$ in metrics); still $O(n^2 c_d)$ per step (verification oracle for $n \lesssim 10\text{k}$, not large-$n$ solver).

---

## 4. Strategy Family 4 — Randomized & Sublinear Sampling

### 4.1 CLARA (Clustering Large Applications — Kaufman & Rousseeuw, 1990)

- **(a) Mathematical Formulation**:
  Draw $s_{\text{draw}}$ independent uniform subsets $S_1, \dots, S_{s_{\text{draw}}} \subset \{1..n\}$ without replacement of size $m_{\text{sub}}$ (classic defaults: $s_{\text{draw}} = 5$, $m_{\text{sub}} = \min(n, 40 + 2k)$; FastCLARA: $m_{\text{sub}} = \min(n, 80 + 4k)$ or $\Theta(\sqrt{n})$). For each $r = 1, \dots, s_{\text{draw}}$, solve $M^{(r)} = \mathrm{PAM}(S_r, k)$ and evaluate on the full dataset $X$:
  $$M_{\text{CLARA}} = \arg\min_{r \in \{1..s_{\text{draw}}\}} \mathrm{TD}_X(M^{(r)}) = \arg\min_{r \in \{1..s_{\text{draw}}\}} \sum_{o=1}^n w_o \min_{m \in M^{(r)}} d(x_o, m).$$
- **(b) Explicit Assumptions**:
  - Arbitrary black-box dissimilarity $d$ (no metric axioms or coordinate space required).
  - Assumes balanced cluster mass: every optimal cluster $C_j^*$ has relative size $\alpha_j = |C_j^*| / n \gg 1 / m_{\text{sub}}$ and a dense core near its optimal medoid.
- **(c) Asymptotic Time & Space Complexity**:
  - **Time**: Running `FastPAM1` / `FasterPAM` on each $m_{\text{sub}}$-point subsample plus full-$X$ evaluation takes:
    $$T_{\text{CLARA}} = O\!\left(s_{\text{draw}} \cdot \big(m_{\text{sub}}^2 (k + T_{\text{swap}}) + k n\big) c_d\right) \quad \text{(empirically } O\big(s_{\text{draw}}(m_{\text{sub}}^2 + kn) c_d\big) \text{ with FasterPAM+LAB)}.$$
  - **Space**: $O(m_{\text{sub}}^2 + n + nd)$ (only an $m_{\text{sub}} \times m_{\text{sub}}$ distance matrix is formed).
- **(d) Objective Quality Guarantees / Trade-offs**: **No multiplicative or additive approximation guarantee** (pure heuristic; worst-case ratio $\mathrm{TD}(M_{\text{CLARA}}) / \mathrm{OPT}_k \to \infty$). Full-$X$ scoring ensures the best of the $s_{\text{draw}}$ candidate sets is retained.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Small-Cluster Miss Probability ($36.8\%$ Failure Rate)**: For an optimal cluster $C_j^*$ of fraction $\alpha_j = |C_j^*| / n$, uniform sampling without replacement of size $m_{\text{sub}}$ misses $C_j^*$ completely with exact hypergeometric probability:
    $$\mathbb{P}(S_r \cap C_j^* = \emptyset) = \frac{\binom{n - |C_j^*|}{m_{\text{sub}}}}{\binom{n}{m_{\text{sub}}}} = \prod_{t=0}^{m_{\text{sub}}-1} \left(1 - \frac{|C_j^*|}{n - t}\right) \le (1 - \alpha_j)^{m_{\text{sub}}} \le e^{-\alpha_j m_{\text{sub}}}.$$
    *Explicit Calculation*: Under classic $m_{\text{sub}} = 40 + 2k$ and $\alpha_j = \frac{1}{10k}$, the per-draw miss probability is $(1 - \frac{1}{10k})^{40+2k} \to e^{-0.2} = 0.8187$ ($0.7865$ at $k=100$). Across $s_{\text{draw}} = 5$ independent draws, $\mathbb{P}(\text{all } s_{\text{draw}} \text{ draws miss } C_j^*) = (0.8187)^5 \approx 0.3679$ (**$36.8\%$ failure probability**). If $C_j^*$ lies at distance $L \gg \mathrm{diam}$, $\mathrm{TD}(M_{\text{CLARA}}) / \mathrm{OPT}_k = \Omega(\alpha_j L / \mathrm{diam}) \to \infty$.
  - **Weight Distortion**: Even if $1$ point of $C_j^*$ enters $S_r$, unweighted PAM assigns it empirical mass $1/m_{\text{sub}}$ instead of $\alpha_j$, distorting split/merge trade-offs by factor $\frac{1}{m_{\text{sub}} \alpha_j}$.
  - **High-$k$ Coupon-Collector Breakdown**: Across $k$ balanced clusters ($\alpha_j = 1/k$), hitting all $k$ clusters w.p. $\ge 1 - \delta$ requires $m_{\text{sub}} \ge k(\ln k + \ln(1/\delta)) = \Theta(k \log k)$. Under $m_{\text{sub}} = 40 + 2k$, the expected number of missed clusters per draw is $k(1 - 1/k)^{40+2k} \approx k e^{-2} \approx 0.1353 k$. Scaling $m_{\text{sub}} = \Theta(k \log k)$ at $k = \Theta(\sqrt{n})$ yields $m_{\text{sub}}^2 = \Theta(n \log^2 n)$, destroying sub-quadratic scaling.
  - **Edge cases**: Must clamp $m_{\text{sub}} \ge \min(n, \max(40+2k, k+1))$ and bypass sampling when $m_{\text{sub}} = n$ or $k \in \{1, n-1, n\}$; duplicates bias uniform draws unless weighted/deduplicated.

### 4.2 CLARANS (Clustering Large Applications Based on Randomized Search — Ng & Han, 1994)

- **(a) Mathematical Formulation**:
  Performs a randomized first-improvement walk on the Johnson swap graph $J(n, k)$ whose edges connect $M$ and $(M \setminus \{m_i\}) \cup \{x_c\}$. Given `numlocal` restarts $L_r \ge 1$ (default $2$) and `maxneighbor` $M_{\max} = \max(250, \lceil 0.0125 \cdot k(n-k) \rceil)$:
  For each restart $r = 1, \dots, L_r$: initialize $M$ uniformly at random; set `fail = 0`; while `fail < M_max`, sample $(m_i, x_c) \sim \mathrm{Unif}(M \times (\{1..n\} \setminus M))$ and evaluate $\Delta \mathrm{TD}(m_i, x_c)$. If $\Delta \mathrm{TD}(m_i, x_c) < -\tau_{\text{tol}} \max(1, \mathrm{TD}(M))$, accept $M \leftarrow (M \setminus \{m_i\}) \cup \{x_c\}$ and reset `fail = 0`; otherwise `fail += 1`. Return the lowest-$\mathrm{TD}$ solution across the $L_r$ restarts.
- **(b) Explicit Assumptions**: Arbitrary black-box dissimilarity $d$; assumes improving swap density in $M \times (\{1..n\} \setminus M)$ remains $\ge \Omega(1 / M_{\max})$ along the trajectory until near convergence.
- **(c) Asymptotic Time & Space Complexity**:
  - **Time**: Without $(n_1, d_1, d_2)$ caching, each neighbor probe costs $O(k n c_d)$. With cached $(n_1, n_2, d_1, d_2)$, each probe evaluates $\Delta \mathrm{TD}(m_i, x_c)$ in $O(n c_d)$ and each accepted swap refreshes $(n_1, n_2, d_1, d_2)$ in $O(n c_d)$ expected ($O(kn c_d)$ worst-case). Over $L_r$ restarts and $S_{\text{acc}}$ accepted swaps:
    $$T_{\text{CLARANS}} = O\!\left(L_r (S_{\text{acc}} + M_{\max}) n c_d\right) \quad \text{(cached } (n_1, d_1, d_2)\text{)}.$$
  - **Space**: $O(n + nd)$ (zero $n \times n$ matrix required).
- **(d) Objective Quality Guarantees / Trade-offs**: **Heuristic local search** with no approximation factor and **not** guaranteed to reach a PAM $1$-swap local optimum (halts whenever $M_{\max}$ random probes miss an improving swap).
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Hidden $\Theta(k n^2 c_d)$ `maxneighbor` Trap**: Under Ng & Han's default $M_{\max} = 0.0125 \cdot k(n-k) = \Theta(kn)$ (for $k \le n/2$), CLARANS performs $\Theta(kn)$ probes of cost $\Theta(n c_d)$ at **every** local optimum:
    $$T_{\text{CLARANS, default}} = \Theta(L_r k n^2 c_d),$$
    which is **$\Theta(k)$ slower** than deterministic `FastPAM1` ($O(n^2 c_d)$ per sweep) while returning an inferior non-local-optimum solution!
  - **Capped-$M_{\max}$ $97.5\%$ Stalling Trap**: If $M_{\max}$ is capped at a constant (e.g., $M_{\max} = 250$) to preserve $O(n)$ per-step scaling, suppose $k-1$ clusters are converged and 1 cluster $C_i$ of size $n/k$ has an off-center medoid with $q_{\text{local}} \le n/k$ improving swaps. The improving swap density is $p = \frac{q_{\text{local}}}{k(n-k)} \le \frac{n/k}{k(n-k)} \approx k^{-2}$. At $k = 100$ ($p \le 10^{-4}$), $\mathbb{P}(\text{find improving swap in } 250 \text{ probes}) = 1 - (1 - 10^{-4})^{250} = 2.47\%$, so CLARANS stalls prematurely with **$\ge 97.5\%$ probability** before polishing a single cluster.
  - **Edge cases**: $k = n$ leaves $\{1..n\} \setminus M = \emptyset$ and crashes unless short-circuited; $k = 1, n-1$ degenerate; without relative $-\tau_{\text{tol}} \max(1, \mathrm{TD})$, floating-point noise resets `fail = 0` infinitely.

---

## 5. Strategy Family 5 — Multi-Armed Bandit Pruning (`BanditPAM`, `BanditPAM++`)

### 5.1 BanditPAM & BanditPAM++ (Tiwari et al., NeurIPS 2020; NeurIPS 2023)

- **(a) Mathematical Formulation & Virtual Arms (SPIMAB) Algebraic Equivalence**:
  - **BUILD (step $t \in \{1, \dots, k\}$)**: Maintain $N_{\text{arm}} = n - t + 1$ candidate arms $x_c \in \{1..n\} \setminus M_{t-1}$. Pulling arm $x_c$ against uniformly sampled reference $x_j$ observes $Y_{c, j} = \min(d(x_j, x_c), d_1(j)) - d_1(j)$ (or $d(x_j, x_c)$ at $t = 1$), with exact mean $\mu_c = \frac{1}{n} \sum_{j=1}^n Y_{c, j} = \frac{1}{n}(\mathrm{TD}(M_{t-1} \cup \{x_c\}) - \mathrm{TD}(M_{t-1}))$ (weighted: multiply by $w_j n / W_{\text{tot}}$ or sample proportional to $w_j$).
  - **SWAP (Virtual Arms / SPIMAB Equivalence Proof)**:
    In exact weighted PAM, swapping $m_i \in M$ out for $x_c \notin M$ changes $\mathrm{TD}$ by $\Delta\mathrm{TD}(m_i, x_c) = \sum_{j=1}^n w_j \Delta_j(m_i, x_c)$, where:
    $$\Delta_j(m_i, x_c) = \begin{cases} \min(d(x_j, x_c), d_2(j)) - d_1(j) & \text{if } n_1(j) = i, \\ \min(0, d(x_j, x_c) - d_1(j)) & \text{if } n_1(j) \neq i. \end{cases}$$
    *BanditPAM* treats all $k(n-k)$ pairs $(i, c)$ as separate arms, incurring an $O(k)$ distance factor in SWAP. *BanditPAM++ (SPIMAB)* treats only the $n-k$ candidates $x_c$ as **real arms**: pulling $x_c$ on reference $x_j$ evaluates **one** distance $d_{jc} = d(x_j, x_c)$ and simultaneously supplies the exact reward for all $k$ **virtual arms** $(i, c)$:
    $$Y_{(i,c), j} = \begin{cases} w_j' \big(\min(d_{jc}, d_2(j)) - d_1(j)\big) & \text{if } i = n_1(j), \\ w_j' \big(\min(0, d_{jc} - d_1(j))\big) & \text{if } i \neq n_1(j), \end{cases}$$
    where $w_j' = w_j \frac{n}{W_{\text{tot}}}$ (so $w_j' = 1$ when unweighted). Since $Y_{(i,c), j} \equiv w_j' \Delta_j(m_i, x_c)$ pointwise, $\mathbb{E}_{j \sim \mathrm{Unif}}[Y_{(i,c), j}] = \frac{1}{W_{\text{tot}}} \Delta\mathrm{TD}(m_i, x_c)$ is algebraically exact.
  - **$O(1)$ Lazy Non-Owner Delta Trick vs. $(d_1, d_2)$ Refresh Cost**:
    For all $k-1$ non-owner medoids $i \neq n_1(j)$, $Y_{(i,c), j}$ takes the identical scalar value $\delta_{\text{non}}(j, c) = w_j' \min(0, d_{jc} - d_1(j))$. Letting $i^* = n_1(j)$, the owner difference is:
    $$Y_{(i^*,c), j} - \delta_{\text{non}}(j,c) = \begin{cases} 0 & \text{if } d_{jc} < d_1(j), \\ w_j' \big(\min(d_{jc}, d_2(j)) - d_1(j)\big) & \text{if } d_{jc} \ge d_1(j). \end{cases}$$
    Accumulating one shared non-owner pair $(\Sigma_{\text{non}}(c), Q_{\text{non}}(c))$ and sparse owner corrections $(\Sigma_{\text{own}}[i], Q_{\text{own}}[i])$ reduces per-pull arithmetic from $O(k)$ to **$O(1)$**, recovering exact sums $\Sigma_{\text{non}}(c) + \Sigma_{\text{own}}[i]$ and sums-of-squares $Q_{\text{non}}(c) + Q_{\text{own}}[i]$ at round boundaries.
    *Hidden $(d_1, d_2)$ Refresh Cost*: On an accepted swap $(m_i \to x_c)$, points with $n_1(j) = i$ or $n_2(j) = i$ must rescan all $k$ medoids to restore $d_2(j)$, costing **$O(n c_d)$ expected** on balanced clusters ($\sim 2n/k$ affected points) and **$O(k n c_d)$ worst-case** when $m_i$ is a hub!
  - **Confidence Bound & PIC**: After pilot batch $B_0$ (e.g., $100$) and adaptive pulls $t_a \le n$, BanditPAM sets $\hat{\sigma}_a = \widehat{\mathrm{std}}(Y_a)$ and $C_a(t_a) = \hat{\sigma}_a \sqrt{\frac{2 \ln(1/\delta')}{t_a}}$ with $\delta' = n^{-3}$, eliminating arm $a$ when $\hat{\mu}_a - C_a(t_a) > \min_b (\hat{\mu}_b + C_b(t_b))$. BanditPAM++ also introduces **PIC (Permutation-Invariant Cache)**, reusing a single fixed permutation $\pi$ of $\{1..n\}$ across all BUILD steps and SWAP iterations to cache $d(x_c, x_{\pi[r]})$.
- **(b) Explicit Assumptions**:
  - Bounded or $\sigma_a$-sub-Gaussian arm distributions $\{Y_{a,j}\}_{j=1}^n$ (no metric axioms required).
  - Empirical variance validity: pilot batch $B_0$ accurately estimates true scale $\sigma_a$.
  - Non-degenerate gap spectrum: $\sum_{a=1}^{N_{\text{arm}}} \min\big(\frac{\sigma_a^2 \ln n}{\Delta_a^2}, n\big) = O(N_{\text{arm}} \ln n)$, where $\Delta_a = \mu_a - \mu_{a^*}$.
- **(c) Asymptotic Time & Space Complexity**:
  - **BanditPAM**: BUILD $O(k n \ln(n/\delta) c_d)$; SWAP $O(T_{\text{swap}} k n \ln(n/\delta) c_d)$ under gap assumption; Space $O(nk)$.
  - **BanditPAM++**: BUILD $O(k n \ln(n/\delta) c_d)$; SWAP distance evaluations $O(T_{\text{swap}} n \ln(n/\delta) c_d)$ + $O(T_{\text{swap}} k n)$ virtual-arm round checks + up to $O(kn c_d)$ $(d_1, d_2)$ refresh per accepted swap; Space $O(nk + n B_{\text{pic}})$.
- **(d) Objective Quality Guarantees / Trade-offs**: Matches exact greedy PAM BUILD and steepest-descent SWAP decisions w.p. $\ge 1 - O(n^{-1})$ (via union bound with $\delta' = n^{-3}$ over $O(k n^2)$ events) **conditional on valid CIs**; finds only a PAM $1$-swap local optimum ($\le 5\,\mathrm{OPT}_k$ in metric spaces).
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Near-Tie $\Theta(n^2)$ Collapse Proof**:
    Consider a dense cluster $C$ of $n_C = \Theta(n/k)$ points around its geometric median $g^* \in \mathbb{R}^d$ with radius $R_C$ ($\sigma_a = \Theta(R_C)$). For candidates $x_1, x_2 \in B(g^*, \eta)$, the triangle inequality gives $|Y_{1,j} - Y_{2,j}| \le d(x_1, x_2) \le 2\eta \implies |\mu_1 - \mu_2| \le 2\eta$ (and around a smooth convex minimum $g^*$ in $\mathbb{R}^d$, $\nabla f(g^*) = 0 \implies \Delta_a = \Theta(\eta^2 / R_C)$). Full **$\Theta(n^2 c_d)$ collapse** occurs whenever $\Theta(n)$ arms satisfy $\Delta_a = O\big(\sigma_a \sqrt{\frac{\ln n}{n}}\big)$, which arises rigorously on:
    1. **Symmetric manifolds** (rings, spheres, tori, regular grids, where $\Theta(n)$ points have exact ties $\Delta_a = 0$ or $O(R_C/\sqrt{n})$ perturbation);
    2. **Duplicate-heavy datasets** ($\Theta(n)$ identical points near $g^*$);
    3. **High-$d$ distance concentration** ($\frac{D_{\max}-D_{\min}}{\bar{D}} = O(d^{-1/2})$).
    In all three regimes, $\Theta(n)$ arms saturate $t_a = n$, forcing **$\Theta(n^2 c_d)$** work in BanditPAM++ ($\Theta(k n^2 c_d)$ in BanditPAM SWAP) — slower than deterministic `FastPAM1`! Even in asymmetric smooth balls of low dimension $d \le 3$, quadratic Taylor gaps $\Delta_a \propto R_C (m/n_C)^{2/d}$ drive $m = \Theta(n_C^{1 - d/4})$ arms to $t_a = n$, yielding superlinear $\Omega(n^{2 - d/4})$ runtime.
  - **Pilot $\hat{\sigma}_a$ Outlier Blindness ($447\times$ Underestimation) & Missing Empirical Bernstein Linear Term**:
    Suppose $n - r$ points lie in a unit-radius cluster and $r = 0.002 n$ points form a distant outlier cluster $C_{\text{out}}$ at distance $L = 10^4$. With pilot batch $B_0 = 100$:
    $$\mathbb{P}(S_{\text{pilot}} \cap C_{\text{out}} = \emptyset) = (1 - 0.002)^{100} = 0.8186 \quad (81.9\%)$$
    (and still $36.8\%$ at $B_0 = 500$). On that $81.9\%$ event, $\hat{\sigma}_a \le 1$, whereas true $\sigma_a \approx L\sqrt{0.002 \cdot 0.998} = 446.77$ — confidence intervals are **$447\times$ too narrow**, causing BanditPAM/BanditPAM++ to miss $C_{\text{out}}$ during BUILD and incur an unbounded $\Omega(r L)$ cost error!
    Furthermore, **Maurer–Pontil (2009) Empirical Bernstein** for bounded $Y_s \in [a, b]$ with range $R = b - a$ and sample variance $V_t = \frac{1}{t-1}\sum_{s=1}^t (Y_s - \hat{\mu}_t)^2$ proves w.p. $\ge 1 - \delta'$:
    $$|\mu - \hat{\mu}_t| \le \sqrt{\frac{2 V_t \ln(2/\delta')}{t}} + \frac{7 R \ln(2/\delta')}{3(t - 1)}.$$
    BanditPAM's Gaussian CI omits the **mandatory linear range term** $\frac{7 R \ln(2/\delta')}{3(t - 1)}$, which requires $t = \Omega(R \ln(1/\delta') / \Delta_a)$ samples before ruling out an unseen outlier of scale $R = L$.
  - **Large-$k$ BUILD $\Omega(k n B_0 c_d)$ Bottleneck**: BUILD runs $k$ sequential rounds pulling every remaining arm at least $B_0$ times: $\sum_{t=1}^k (n - t + 1) B_0 = B_0 \big(kn - \frac{k(k-1)}{2}\big) = \Omega(k n B_0 c_d)$ (at $n = 10^5, k = 500, B_0 = 100$, $\approx 5 \times 10^9$ distance calls before SWAP starts), plus $T_{\text{swap}} = \Theta(k)$ SWAP iterations.
  - **PIC Cross-Iteration Statistical Correlation**: Reusing one fixed permutation $\pi$ causes all BUILD steps and SWAP iterations to share prefix $\pi[1:B_0]$; if $\pi[1:B_0]$ misses $C_{\text{out}}$, every step is jointly blind to $C_{\text{out}}$.
  - **Edge cases**: $k=1$ (BUILD step 1 only, $d_2 = +\infty$); $k=n-1$ (trivial exact scan beats bandit overhead); $k=n$; duplicates (exact $\Delta_a = 0$ ties force $t_a = n$ unless collapsed); asymmetric $d$ (strictly $d(x_{\text{ref}}, x_c)$); ties within $\tau_{\text{tol}}$ require an explicit pull cap (`tie_budget`).

---

## 6. Strategy Family 6 — Coresets & Sensitivity Sampling

### 6.1 Strong Sensitivity Coreset (Feldman–Langberg 2011; Cohen-Addad et al., STOC 2021 & 2022)

- **(a) Mathematical Formulation & Full Weighted Sensitivity Proof**:
  Let $(X, d)$ be a **symmetric metric** with positive weights $w_x > 0$ ($\mathrm{Cost}(X, C) := \sum_{x \in X} w_x \min_{c \in C} d(x, c)$).
  1. Compute an $(\alpha, \beta)$-bicriteria approximation $A \subset X$ with $|A| = \beta k$ and $\mathrm{Cost}(X, A) \le \alpha \cdot \mathrm{OPT}_k$ (e.g., $D^1$-sampling / $k$-median++ gives $\mathbb{E}[\alpha] = O(\log k), \beta = 1$ in $O(n k c_d)$; Meyerson online gives $\alpha = O(1), \beta = O(\log n)$ in $O(n k \log n \cdot c_d)$).
  2. Partition $X$ into Voronoi cells $\{C_1, \dots, C_{|A|}\}$ around $A = \{a_1, \dots, a_{|A|}\}$ with cell weights $W_j = \sum_{y \in C_j} w_y$.
  3. **Theorem (Weighted & Unweighted Sensitivity Bound)**:
     Assume $\mathrm{Cost}(X, A) > 0$ (if $\mathrm{Cost}(X, A) = 0$, $X$ has $\le |A|$ distinct support points; deduplicate $X$ with $0$ error). Define per-unit-weight sensitivity for $x \in C_j$:
     $$s(x) := \alpha \frac{d(x, a_j)}{\mathrm{Cost}(X, A)} + \frac{\alpha + 1}{W_j}.$$
     *Proof*: Let $C \subseteq X$ be **any** $k$-point center set ($|C| = k$), so $\mathrm{Cost}(X, A) \le \alpha \, \mathrm{OPT}_k \le \alpha \, \mathrm{Cost}(X, C)$. For any $x \in C_j$ and any $y \in C_j$, two applications of the **triangle inequality** and **symmetry** ($d(a_j, y) = d(y, a_j)$) yield:
     $$d(x, C) \le d(x, a_j) + d(a_j, C) \le d(x, a_j) + d(y, a_j) + d(y, C).$$
     Taking the $w_y$-weighted average over $y \in C_j$ (multiplying by $w_y / W_j$ and summing):
     $$d(x, C) \le d(x, a_j) + \frac{1}{W_j} \sum_{y \in C_j} w_y d(y, a_j) + \frac{1}{W_j} \sum_{y \in C_j} w_y d(y, C) \le d(x, a_j) + \frac{\mathrm{Cost}(X, A) + \mathrm{Cost}(X, C)}{W_j}.$$
     Multiplying by $\frac{w_x}{\mathrm{Cost}(X, C)}$ and substituting $\frac{1}{\mathrm{Cost}(X, C)} \le \frac{\alpha}{\mathrm{Cost}(X, A)}$ in the first term and $\frac{\mathrm{Cost}(X, A)}{\mathrm{Cost}(X, C)} \le \alpha$ in the second:
     $$\frac{w_x d(x, C)}{\mathrm{Cost}(X, C)} \le \alpha \frac{w_x d(x, a_j)}{\mathrm{Cost}(X, A)} + \frac{(\alpha + 1) w_x}{W_j} = w_x s(x).$$
     Summing over all $x \in X$ gives the **total sensitivity**:
     $$S := \sum_{x \in X} w_x s(x) = \alpha \frac{\sum_{x \in X} w_x d(x, a_{j(x)})}{\mathrm{Cost}(X, A)} + (\alpha + 1) \sum_{j: W_j > 0} \frac{\sum_{x \in C_j} w_x}{W_j} \le \alpha + (\alpha + 1)|A| = O(\alpha \beta k)$$
     (with equality when every $a_j \in A$ has $W_j > 0$). $\blacksquare$
  4. Sample $m$ points i.i.d. with probability $p(x) = \frac{w_x s(x)}{S}$, forming weighted coreset $(W, \tilde{w})$ where each sampled copy receives weight $\tilde{w}(x) = \frac{S}{m s(x)}$ (summed over repeat hits and normalized so $\sum_{x \in W} \tilde{w}(x) = W_{\text{tot}}$ exactly, since $\mathbb{E}[\sum \tilde{w}] = W_{\text{tot}}$).
- **(b) Explicit Assumptions**: Strict symmetric metric (`is_metric=True`) and positive weights. *(For `sqeuclidean` / normalized `cosine`, $D^2$-weak-triangle inequality $d(x,z) \le 2d(x,y) + 2d(y,z)$ replaces constants $\alpha, \alpha+1$ by $2\alpha, 4(\alpha+1)$.)*
- **(c) Asymptotic Time, Space & Tight Coreset Size Bounds**:
  - **Tight Coreset Sizes $m$ (w.p. $\ge 1 - \delta$)**:
    - General finite metric: $m = \Theta\!\left(\frac{k \ln n + \ln(1/\delta)}{\epsilon^2}\right)$ (matching upper/lower bound, Cohen-Addad et al., STOC 2021).
    - Doubling metric of dimension $D_{\text{doub}}$: $m = \Theta\!\left(\frac{k D_{\text{doub}} + \ln(1/\delta)}{\epsilon^2}\right)$.
    - Euclidean $\mathbb{R}^d$: independent of $(n, d)$, $\tilde{O}(k \epsilon^{-4})$ (STOC 2021) and improved $\tilde{O}(\min(k \epsilon^{-3}, k^{4/3} \epsilon^{-2}))$ (STOC 2022 terminal embedding).
  - **Time**: Coreset build $O(n k c_d)$ ($D^1$-seeding + Voronoi assignment) + weighted `Batched-FasterPAM` on $(W, \tilde{w})$ in $O(m^2 T_{\text{swap}} c_d)$ + full-$X$ snapping in $O(n k c_d + T_{\text{snap}})$.
  - **Space**: $O(nd + m^2)$.
- **(d) Objective Quality Guarantees / Trade-offs**: **Strong $(1 + \epsilon)$ multiplicative coreset**: w.p. $\ge 1 - \delta$, simultaneously for all $C \subseteq X$ with $|C| = k$:
  $$(1 - \epsilon) \mathrm{TD}_X(C) \le \mathrm{TD}_{W, \tilde{w}}(C) \le (1 + \epsilon) \mathrm{TD}_X(C).$$
  Combined with a $\gamma$-approximate solver on $(W, \tilde{w})$ (e.g., $\gamma = 5$ for PAM $1$-swap), the global solution $M_W \subseteq X$ achieves $\mathrm{TD}_X(M_W) \le \gamma \frac{1+\epsilon}{1-\epsilon} \mathrm{OPT}_k$.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **The Discrete-Center $2\times$ Trap ($C \subseteq W$ vs. $C \subseteq X$)**:
    The strong coreset theorem preserves $\mathrm{TD}_X(C)$ over all $C \subseteq X$, **NOT** when medoids are restricted to $W$!
    *Counterexample*: Construct $k$ separated star-metrics, each with a central hub $o_j \in X$ and $n/k - 1$ leaves at distance $R$ from $o_j$ (leaf-to-leaf distance $2R$, inter-star distance $L \gg R$). Optimal $\mathrm{OPT}_k = (n - k) R \approx nR$. The sensitivity of hub $o_j$ is $s(o_j) = \frac{\alpha+1}{n/k}$ with $S = \alpha + (\alpha+1)k$, so $\mathbb{P}(o_j \in W) \le m \cdot \frac{(\alpha+1)k}{n(\alpha + (\alpha+1)k)} \le \frac{m}{n} = O(m / n) \ll 1$ for $m \ll n$ (the factor $k$ cancels with $S$, while the expected number of captured hubs across all $k$ stars is $\le k m / n$, still leaving $\ge k(1 - m/n)$ missed hubs when $m \ll n$). Thus w.h.p. $o_j \notin W$, forcing any discrete medoid $M_W \subseteq W$ to choose leaves at $2R$ distance from peers, yielding $\mathrm{TD}_X(M_W) \approx 2 n R = 2\,\mathrm{OPT}_k$!
    *Mandatory Repair*: Never stop at $M_W \subseteq W$; assign all $X$ to $M_W$ ($O(nk c_d)$) and run full-$X$ $1$-medoid snapping (`Weiszfeld` + top-$r$, `coord-median` + top-$r$, or `trimed` in §7.2 / §2.1).
  - **High-$k$ Coreset Explosion ($m > n$)**: At $n = 10^6, k = \sqrt{n} = 10^3, \epsilon = 0.1$, $k \epsilon^{-2} \ln n \approx 1.38 \times 10^6 > n$ (and $k \epsilon^{-4} = 10^7 > n$). Coreset compression exceeds $n$, requiring a strict size cap ($m \le \min(\lfloor 0.5 n \rfloor, m_{\text{cap}})$) and Regime 3 routing.
  - **`Cost(X, A) == 0` Zero-Division**: When $X$ has $\le |A|$ unique points, $\mathrm{Cost}(X, A) = 0$; must collapse duplicates before dividing by $\mathrm{Cost}(X, A)$.
  - **Edge cases**: $k=1$ or $k \in \{n-1, n\}$ (Regime 0 faster); asymmetric $d$ (**invalid** — sensitivity proof relies on $d(a_j, y) = d(y, a_j)$); non-metric black-box $d$ (**invalid**).

### 6.2 Lightweight Coresets (Bachem, Lucic, & Krause, KDD 2018)

- **(a) Mathematical Formulation**: Avoid $O(nk)$ bicriteria seeding; pick a single reference center $\bar{\mu} \in X$ (or coordinate mean in $\mathbb{R}^d$), assign sampling distribution:
  $$q(x) = \frac{1}{2 W_{\text{tot}}} + \frac{1}{2} \frac{d(x, \bar{\mu})}{\mathrm{Cost}(X, \{\bar{\mu}\})}$$
  (with $0$-cost guard if $\mathrm{Cost}(X, \{\bar{\mu}\}) = 0$), and draw $m$ i.i.d. points with weights $\tilde{w}(x) = \frac{1}{m q(x)}$ (rescaled to preserve $W_{\text{tot}}$).
- **(b) Explicit Assumptions**: Metric space (or $D^2$ weak-metric).
- **(c) Asymptotic Time & Space Complexity**: $O(n c_d)$ coreset build (no $k$ factor) + $O(m^2 T_{\text{swap}} c_d)$ solve; $O(n + nd + m^2)$ space.
- **(d) Objective Quality Guarantees / Trade-offs**: Multiplicative + **Additive** guarantee w.p. $\ge 1 - \delta$:
  $$\big|\mathrm{TD}_{W, \tilde{w}}(C) - \mathrm{TD}_X(C)\big| \le \epsilon\,\mathrm{TD}_X(C) + \epsilon\,\mathrm{Cost}(X, \{\bar{\mu}\}).$$
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Additive-Error Blowup**: If $k \ge 2$ clusters have radius $r$ and mutual separation $L \gg r$, then $\mathrm{Cost}(X, \{\bar{\mu}\}) = \Omega(n L)$ while $\mathrm{OPT}_k \le n r$. Thus the additive error $\epsilon n L$ exceeds $\mathrm{OPT}_k$ whenever $\epsilon > r/L$; achieving $(1+\epsilon')$ relative error requires $m = \Omega((L/r)^2 \epsilon'^{-2})$, destroying sublinearity. Same metric/asymmetry/`Cost==0` edge cases as §6.1.

---

## 7. Strategy Family 7 — Continuous Relaxations, Dimensionality Reduction, & Graph/ANN

### 7.1 $k$-means++ / Elkan + Nearest-Point Snap

- **(a) Mathematical Formulation**: Run $D^2$-seeding followed by Lloyd/Elkan updates minimizing $\sum_{j=1}^k \sum_{x \in C_j} w_x \|x - \mu_j\|_2^2$, then snap each continuous centroid $\mu_j \in \mathbb{R}^d$ to $m_j = \arg\min_{x \in C_j} \|x - \mu_j\|_2$.
- **(b) Explicit Assumptions**: $X \subset \mathbb{R}^d$, $\ell_2^2$ Euclidean geometry, isotropic outlier-free clusters; Elkan additionally assumes the triangle inequality.
- **(c) Asymptotic Time & Space Complexity**: Mini-batch $O(T_{\text{mb}} b k d + n k d)$, Elkan $O(n k d + n d T_{\text{iter}})$ typical ($O(n k d T_{\text{iter}})$ worst-case); Space $O(nd + nk)$ or $O(nd + bk)$.
- **(d) Objective Quality Guarantees / Trade-offs**: Pure heuristic for $\ell_2$ $k$-medoids ($k$-means++ $O(\log k)$ bound holds only for $\ell_2^2$, **not** $\ell_2$).
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **$\ell_2^2$ Mean vs. $\ell_2$ Medoid Breakdown ($2\times$ Single-Cluster / Unbounded $k$-Cluster Split)**: With $n-2$ points at $0$, $1$ outlier at $L$, and $1$ decoy at $\frac{L}{n}$, the sample mean $\bar{\mu} = \frac{L}{n}\big(1 + \frac{1}{n}\big)$ snaps to the decoy at $\frac{L}{n}$ with $\ell_2$ cost $(n-2)\frac{L}{n} + \big(L - \frac{L}{n}\big) = \big(2 - \frac{3}{n}\big)L \approx 2L$ vs. optimal $L + \frac{L}{n} \approx L$ at $0$ (**$2\times$ worse for $k=1$** as $n \to \infty$). For $k \ge 2$, $\ell_2^2$ variance forces Lloyd/$k$-means++ to dedicate an entire medoid to the single outlier ($L^2$ dominates) while merging dense clusters, causing **unbounded $\Omega(n)$** $\ell_2$ cost error.
  - **Bimodal $40\%$ Failure (Zero Outliers)**: Place $0.7$ mass at $0$, $0.3$ mass at $10$, and a point at $3$: the mean is $0.7(0) + 0.3(10) = 3$, yielding snapped $\ell_2$ cost $0.7(3) + 0.3(7) = 4.2$ vs. true medoid $0$ cost $0.3(10) = 3.0$ ($4.2/3.0 = 1.40$, exact **$40\%$ penalty**).
  - **Triangle-Inequality Violation ($\ell_2^2$ & Cosine)**: Because $1^2 + 1^2 = 2 < 4 = 2^2$ ($\ell_2^2$) and $2(1-\cos(\pi/4)) \approx 0.5858 < 1$ (`cosine`), Elkan bounds are **mathematically invalid** for both $\ell_2^2$ and `cosine`!
  - **Edge cases**: Inapplicable to `manhattan`, `chebyshev`, `precomputed`, and asymmetric $\mathbf{D}$; duplicates skew means vs. medians.

### 7.2 Vardi–Zhang Weiszfeld + Snap ($\ell_2$) & Coordinate Median ($\ell_1$)

- **(a) Mathematical Formulation**:
  - **$\ell_2$ Vardi–Zhang (2000) Regularized Weiszfeld**: Given weighted cluster $C_j = \{(x_i, w_i)\}_{i=1}^{n_j} \subset \mathbb{R}^d$, minimize $f(z) = \sum_{x_i \in C_j} w_i \|x_i - z\|_2$. At iterate $z^{(t)}$, define the coinciding set $A(z) = \{x_i \in C_j : \|x_i - z\|_2 \le \tau_0\}$, coinciding weight $\eta(z) = \sum_{x_i \in A(z)} w_i$, non-coinciding operator $T(z)$, and subgradient residual norm $R(z)$:
    $$T(z) = \frac{\sum_{x_i \notin A(z)} \frac{w_i}{\|x_i - z\|_2} x_i}{\sum_{x_i \notin A(z)} \frac{w_i}{\|x_i - z\|_2}}, \qquad R(z) = \left\|\sum_{x_i \notin A(z)} w_i \frac{x_i - z}{\|x_i - z\|_2}\right\|_2.$$
    The globally convergent Vardi–Zhang modified Weiszfeld update is:
    $$z^{(t+1)} = \max\!\left(0,\; 1 - \frac{\eta(z^{(t)})}{R(z^{(t)})}\right) T(z^{(t)}) + \min\!\left(1,\; \frac{\eta(z^{(t)})}{R(z^{(t)})}\right) z^{(t)}$$
    (with convention $\eta/R = 1$ when $R(z^{(t)}) = 0$, since $0 \in \partial f(z^{(t)})$ certifies optimality). Halt when $\|z^{(t+1)} - z^{(t)}\|_2 \le \tau_{\text{snap}}$ or $t = T_W$ (typically $10$–$30$), evaluate the `top_r` ($r = 8$) points in $C_j$ closest to $z^*$, and return $m_j = \arg\min_{x \in \mathrm{Top}_r} \sum_{y \in C_j} w_y \|y - x\|_2$.
  - **$\ell_1$ Coordinate Median**: Since $\sum_{x_i \in C_j} w_i \|x_i - z\|_1 = \sum_{u=1}^d \sum_{x_i \in C_j} w_i |x_{i,u} - z_u|$ is separable across coordinates, $g_{j,u}^*$ is the exact weighted 1D median of $\{x_{i,u}\}_{x_i \in C_j}$, computed in $O(n_j d)$ linear time without IRLS iterations, followed by `top_r` $\ell_1$ snapping in $C_j$.
- **(b) Explicit Assumptions**: Coordinate space $\mathbb{R}^d$ with $\ell_2$ (Weiszfeld) or $\ell_1$ (coordinate median), operating on a fixed Voronoi partition $\{C_j\}_{j=1}^k$.
- **(c) Asymptotic Time & Space Complexity**:
  - **$\ell_2$ Weiszfeld + top-$r$ snap**: $O(n d T_W + r n d)$ across all $k$ clusters (**independent of $k$**!). Space $O(nd)$.
  - **$\ell_1$ Coordinate Median + top-$r$ snap**: $O(nd + r nd)$ (linear in $nd$).
- **(d) Objective Quality Guarantees — Full $2$-Approximation Proof & $(1+\epsilon)$ Tightness**:
  Let $g_j^* \in \mathbb{R}^d$ be the continuous weighted $1$-median ($\ell_2$ or $\ell_1$), $m_j^* \in C_j$ the exact discrete $1$-medoid, $m_j = \arg\min_{x \in C_j} \|x - g_j^*\|$, and $W_j = \sum_{x \in C_j} w_x$. By the triangle inequality and $\min \le \text{weighted mean}$:
  $$\begin{aligned}
  \sum_{x \in C_j} w_x \|x - m_j\| &\le \sum_{x \in C_j} w_x \big(\|x - g_j^*\| + \|g_j^* - m_j\|\big) = \sum_{x \in C_j} w_x \|x - g_j^*\| + W_j \min_{y \in C_j} \|g_j^* - y\| \\
  &\le \sum_{x \in C_j} w_x \|x - g_j^*\| + W_j \cdot \frac{1}{W_j} \sum_{y \in C_j} w_y \|g_j^* - y\| = 2 \sum_{x \in C_j} w_x \|x - g_j^*\| \le 2 \sum_{x \in C_j} w_x \|x - m_j^*\|.
  \end{aligned}$$
  *Typical $(1 + \epsilon)$ Tightness*: Whenever the nearest data point lies within $\|g_j^* - m_j\| \le \epsilon \bar{R}_j$ where $\bar{R}_j = \frac{1}{W_j} \sum_{x \in C_j} w_x \|x - g_j^*\|$, the same chain yields $\le (1 + \epsilon) \sum_{x \in C_j} w_x \|x - m_j^*\|$. Selecting the best of `top_r` ($r=8$) is strictly $\le$ the $r=1$ bound.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Hollow-Shell / Cross-Polytope $2\times$ Tightness**: In $\ell_1$ on $\{\pm e_1, \dots, \pm e_d\}$, $g^* = 0$ has cost $2d$, whereas snapping to $e_1$ costs $2(d-1)\cdot 2 + 2 = 4d - 2$ (ratio $2 - 1/d \to 2$); in $\ell_2$ on $S^{d-1}$, the ratio reaches $\sqrt{2}$.
  - **Fixed-Partition Lock-In**: Snapping cannot relocate mass across clusters; it must be preceded by coreset PAM / $D^1$-partitioning and followed by local/bandit SWAPs.
  - **Edge cases**: $k=1$ yields a provable $2$-approx 1-medoid directly; empty cells ($|C_j| = 0$) re-seed from the highest-$d_1(o)$ point; singleton cells return the point directly; coinciding/duplicate points are handled safely by Vardi–Zhang $\eta(z)$ with $\tau_0 = 10^{-12} \cdot \mathrm{scale}$ without $0/0$ division; inapplicable to non-$\mathbb{R}^d$/asymmetric/non-metric inputs (route to `trimed` or exact fallback).

### 7.3 Convex Relaxations (`DS3`, Frank-Wolfe, Sinkhorn OT)

- **(a) Mathematical Formulation**: Relax $Z \in \{0,1\}^{n \times n}$ to $Z \in [0,1]^{n \times n}$:
  $$\min_{Z \ge 0} \sum_{i,j=1}^n w_j d(x_j, x_i) Z_{ij} + \lambda \sum_{i=1}^n \|Z_{i,:}\|_p \quad \text{s.t.} \quad \sum_{i=1}^n Z_{ij} = 1\;\forall j \quad \big(\text{or } \sum_i \max_j Z_{ij} \le k\big),$$
  solved via ADMM (DS3, Elhamifar et al. TPAMI 2016), Frank-Wolfe, or Sinkhorn entropic OT $\min_{P \in U(r,c)} \langle \mathbf{D}, P \rangle - \varepsilon H(P)$.
- **(b) Explicit Assumptions**: Full $n \times n$ matrix $\mathbf{D}$ (arbitrary dissimilarity).
- **(c) Asymptotic Time & Space Complexity**: **$\Theta(n^2 T_{\text{iter}})$ time** and **$\Theta(n^2)$ space**.
- **(d) Objective Quality Guarantees / Trade-offs**: Convex relaxation lower bound; rounding fractional $Z$ to $k$ integral medoids incurs $O(1)$–$O(\log n)$ gap.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**: **Quadratic $\Theta(n^2 T_{\text{iter}})$ Wall** renders it intractable for $n > 20\text{k}$ (viable only on small coresets $|W| \le 5\text{k}$); $\lambda$ requires binary search to hit exact cardinality $k$; Sinkhorn underflows at small $\varepsilon$ without log-domain stabilization; degenerate at $k=1, n-1, n$.

### 7.4 Dimensionality Reduction & Kernel Proxies (`JL`, `FJLT`, `RFF`, `Nyström`)

- **(a) Mathematical Formulation**:
  - **JL / FJLT**: Project $X \in \mathbb{R}^{n \times d} \mapsto \tilde{X} = X R^\top \in \mathbb{R}^{n \times d'}$ with $d' = O(\epsilon^{-2} \ln n)$ (Johnson–Lindenstrauss) or **$d' = O(\epsilon^{-2} \ln(k/\epsilon))$** (Makarychev, Makarychev, & Razenshteyn, STOC 2019 — independent of $n$ for preserving $k$-clustering cost!).
  - **RFF / Nyström**: Low-rank kernel feature map $\phi(x) \in \mathbb{R}^r$ with $K(x,y) \approx \phi(x)^\top \phi(y)$.
- **(b) Explicit Assumptions**: $\mathbb{R}^d$ with $\ell_2$ (JL) or positive-definite shift-invariant kernel with rapid spectral decay (RFF/Nyström).
- **(c) Asymptotic Time & Space Complexity**: Dense JL $O(n d d')$; FJLT $O(n d \ln d + d'^3)$; Nyström $O(n r d + r^3)$; downstream distance cost drops from $O(d)$ to $O(d')$ or $O(r)$. Space $O(n d')$.
- **(d) Objective Quality Guarantees / Trade-offs**: $(1 \pm \epsilon)$ pairwise $\ell_2$ distortion w.p. $\ge 1 - n^{-c}$ (hence $(1 + O(\epsilon))$ $\ell_2$ $k$-medoids preservation); RFF/Nyström preserve only kernel-induced squared distances.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Moderate-$d$ Slowdown**: Even with Makarychev's $d' = c \epsilon^{-2} \ln(k/\epsilon)$, at $k = 100, \epsilon = 0.1$, $d' \approx 700\text{--}1{,}500$, **increasing** runtime whenever $d \le 1{,}024$!
  - **Brinkman–Charikar (2005) $\ell_1$ Non-Embeddability**: $\ell_1^d$ cannot be linearly (or low-distortion) embedded into $\ell_1^{d'}$ for $d' = n^{o(1)}$; JL fails completely for $\ell_1$, $\ell_\infty$, Hamming, Jaccard, and arbitrary dissimilarities.
  - **High-$d$ Concentration & Hubness**: By Beyer et al. (1999), $\frac{D_{\max}-D_{\min}}{D_{\min}} = O(d_{\text{eff}}^{-1/2}) \to 0$, collapsing BanditPAM gap-to-std ratios $\Delta_a / \sigma_a$, inducing Radovanović hubness, and breaking spatial trees.
  - **Edge cases**: $k=1, n-1, n$, duplicates, asymmetric/non-metric invalid.

### 7.5 Graph & ANN-Accelerated SWAPs (`HNSW`, `$k$-NN` Graph)

- **(a) Mathematical Formulation**:
  Decompose PAM SWAP delta into a non-positive stealing term and a non-negative removal-loss term:
  $$\Delta \mathrm{TD}(m_i, x_c) = \underbrace{\sum_{x_o : d(x_o, x_c) < d_1(o)} w_o \big(d(x_o, x_c) - d_1(o)\big)}_{\Delta^-(x_c) \le 0} + \underbrace{\sum_{x_o \in C_i : d(x_o, x_c) \ge d_1(o)} w_o \big(\min(d(x_o, x_c), d_2(o)) - d_1(o)\big)}_{\Delta^+(m_i, x_c) \ge 0}.$$
  Construct an HNSW or $k_{\text{nn}}$ graph on $X$ (or **on the $k$ medoids $M$ only**), restrict candidate swaps for $m_i$ to $N_{k_{\text{nn}}}(m_i)$, and evaluate $\Delta^-(x_c)$ via reverse-nearest-neighbor / neighborhood search.
- **(b) Explicit Assumptions**: Metric or cosine structure with bounded doubling/expansion constant so ANN recall stays high.
- **(c) Asymptotic Time & Space Complexity**:
  - **Full-$X$ HNSW**: Build $O(n \ln n \cdot M_{\text{ef}} c_d)$, space $O(n M_{\text{graph}})$; SWAP sweep evaluating $\Delta^-(x_c)$ over $O(n/k)$ points for $k \cdot k_{\text{nn}}$ candidates costs $O(k_{\text{nn}} n c_d)$.
  - **Medoid-Only $k_{\text{nn}}$ Graph (High-$k$ Fix)**: Building $k_{\text{nn}}$ over $M$ ($|M| = k$) costs only $O(k^2 c_d)$ (or $O(k \ln k \cdot c_d)$ if $k > 10^4$), eliminating the full-$n$ HNSW build!
- **(d) Objective Quality Guarantees / Trade-offs**: Local neighborhood heuristic (no global approximation ratio; quality relies on ANN recall and graph connectivity).
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**:
  - **Index Build Amortization Trap**: Building HNSW on full $X$ ($n = 10^6, d = 128$) takes longer than running an entire Coreset + Weiszfeld + FastPAM pipeline!
  - **Teleport-Swap Blindness**: Local $k_{\text{nn}}$ swaps around $m_i$ cannot relocate a redundant medoid across distant clusters to split a high-cost remote mode; requires an explicit top-cost cluster split/teleport pass.
  - **High-$d$ Recall Collapse & Hubness**: For $d_{\text{eff}} \gg 50$, HNSW `efSearch` degrades toward $\Theta(n)$ and RNN pruning fails.
  - **Edge cases**: $k=1, n-1, n$, disconnected components on duplicate-heavy data, asymmetric/non-metric $d$ (breaks undirected HNSW & triangle pruning).

---

## 8. Strategy Family 8 — Hardware-Tiled Kernels & SIMD

### 8.1 Mean-Centered Tiled SGEMM + Fused Epilogue (CPU BLAS & CUDA)

- **(a) Mathematical Formulation**:
  - **For $\ell_2$ / $\ell_2^2$ (`euclidean`, `sqeuclidean`)**: Compute global sample mean $\bar{x} = \frac{1}{n} \sum_{o=1}^n x_o$ in **`float64`** once ($O(nd)$), translate $\tilde{X} = \mathrm{cast}_{\text{dtype}}(X^{\text{f64}} - \mathbf{1}_n \bar{x}^\top)$, and precompute centered squared norms $s_o = \|\tilde{x}_o\|_2^2$ ($O(nd)$). For target row block $T$ ($|T| = m_{\text{blk}}$) and candidate column block $B$ ($|B| = b$):
    1. Tiled GEMM: $G_{TB} = \tilde{X}_T \tilde{X}_B^\top \in \mathbb{R}^{m_{\text{blk}} \times b}$.
    2. Fused Epilogue (in L2 cache / GPU SRAM, never materialized as an $n \times n$ array):
       $$D_{TB}[o, c] = \sqrt{\max\!\big(0,\; s_o + s_c - 2 G_{TB}[o, c]\big)} \quad (\text{omit }\sqrt{\cdot}\text{ for }\ell_2^2),$$
       and accumulate directly into `float64` FastPAM1 / `Batched-FasterPAM` buffers (`DeltaTD[n1(o)]`, `d_xc`) or Voronoi argmin.
  - **For Cosine (`cosine`, $1 - \cos\theta$)**: **NEVER mean-center** (translation shifts the origin and alters angles!). Instead, compute the zero-norm mask $z_o = \mathbb{I}[\|x_o\|_2 = 0]$ and $\ell_2$-normalize non-zero rows $\hat{x}_o = x_o / \|x_o\|_2$ in `float64` once ($O(nd)$), evaluating $D_{TB}[o, c] = \max(0, 1 - (\hat{X}_T \hat{X}_B^\top)[o, c])$ on non-zero pairs under the deterministic zero-norm rule ($d_{\cos}(0,0)=0$, $d_{\cos}(0,u)=d_{\cos}(u,0)=1$ for $\|u\|_2 > 0$).
- **(b) Explicit Assumptions**: Coordinate vectors $X \in \mathbb{R}^{n \times d}$ with inner-product-induced dissimilarity ($\ell_2, \ell_2^2, \cos$). Inapplicable to $\ell_1, \ell_\infty$, DTW, or black-box matrices.
- **(c) Asymptotic Time, Space, & Arithmetic Intensity**:
  - **Space**: $O(nd + b m_{\text{blk}})$ ($< 1\text{ MB}$ tile buffer in L2/SRAM vs. $O(n^2)$ DRAM).
  - **Time**: $O(n^2 d)$ FLOPs per full pass executed at peak BLAS-3 / GPU Tensor-FP32 throughput ($O(n^2 d / \mathrm{TFLOPS})$).
  - **Arithmetic Intensity (FLOPs/byte)**: Reading $(b + m_{\text{blk}}) d$ feature elements plus $5 m_{\text{blk}} + b$ metadata elements (`s_o, s_c, n1(o), d1(o), d2(o), w_o`) of $S_{\text{elem}}$ bytes each for $2 b m_{\text{blk}} d + c_{\text{epi}} b m_{\text{blk}}$ FLOPs yields:
    $$\mathrm{AI} = \frac{2 b m_{\text{blk}} d + c_{\text{epi}} b m_{\text{blk}}}{S_{\text{elem}}\big((b + m_{\text{blk}}) d + 5 m_{\text{blk}} + b\big)} \xrightarrow{d \gg 5} \frac{2 b m_{\text{blk}}}{S_{\text{elem}}(b + m_{\text{blk}})} \;\; [\text{FLOP/byte}].$$
    For `float32` ($S_{\text{elem}} = 4$) with $b = 128, m_{\text{blk}} = 256$: $\mathrm{AI} \approx 42.7\text{ FLOP/byte}$ (compute-bound on i9-13900HX); on RTX 4090 with $b = m_{\text{blk}} = 512$: $\mathrm{AI} \approx 128\text{ FLOP/byte}$.
- **(d) Objective Quality Guarantees / Trade-offs**: Exact distances to machine precision enabling exact `FastPAM1` / `Batched-FasterPAM` $1$-swap local optimality without $O(n^2)$ RAM.
- **(e) Catastrophic Cancellation Proof, Critical Failure Modes, & Edge Cases**:
  - **Translation Invariance Proof**: For any global vector $\bar{x} \in \mathbb{R}^d$, $\tilde{x}_o - \tilde{x}_c = (x_o - \bar{x}) - (x_c - \bar{x}) = x_o - x_c$, so $\|\tilde{x}_o - \tilde{x}_c\|_2 \equiv \|x_o - x_c\|_2$. Subtracting $\bar{x}$ in `float64` before casting to `float32` eliminates the common offset up to $29$ extra mantissa bits.
  - **Exact Cancellation Threshold**: Let $x_o = \bar{x} + \delta_o$ with $\|\bar{x}\|_2 = M \gg r \ge \|\delta_o\|_2$. Each term $\|x_o\|_2^2$, $\|x_c\|_2^2$, and $2 x_o^\top x_c$ has scale $\Theta(M^2)$, whereas the true squared distance $\|x_o - x_c\|_2^2 = \Theta(r^2)$. Under IEEE-754 unit roundoff $u = \frac{1}{2}\epsilon_{\text{mach}}$, intermediate rounding injects $\Omega(u M^2)$ absolute error, giving relative error on $D_{\text{sq}}$:
    $$\frac{|\widehat{D^2} - D^2|}{D^2} = \Omega\!\left(u \left(\frac{M}{r}\right)^2\right).$$
    Total precision loss ($O(1)$ relative error or negative clamped $D^2 \to 0$) occurs when:
    $$\frac{M}{r} \gtrsim u^{-1/2} = \begin{cases} 16 & \text{BF16 } (u = 2^{-8}) \\ 45 & \text{FP16 } (u = 2^{-11}) \\ 4{,}096 & \text{FP32 } (u = 2^{-24}) \\ 9.5 \times 10^7 & \text{FP64 } (u = 2^{-53}). \end{cases}$$
    *(Analytical / numeric verification at $M/r = 10^4$ in `float32` gives `423%` max relative error uncentered vs. `1.50e-7` after `float64` mean-centering.)*
  - **Remaining Hazards**: (i) An extreme outlier pulling $\bar{x}$ far from a tight cluster of radius $r_{\text{local}} \ll \|\bar{x}_{\text{global}} - \bar{x}_{\text{cluster}}\|$ (route to `float64` or direct $(x_o - x_c)^2$ AVX2 fallback when dynamic range $\max_o \|\tilde{x}_o\| / \mathrm{med}_o \|\tilde{x}_o\| > 10^4$); (ii) Low-$d$ ($d \le 8$) where unfused BLAS+NumPy DRAM writes drop $\mathrm{AI} < 1\text{ FLOP/byte}$.

### 8.2 AVX2 / FMA SIMD Kernels for Non-GEMM Metrics ($\ell_1, \ell_\infty$, Direct $\ell_2$)

- **(a) Mathematical Formulation**: For $\ell_1(x_o, x_c) = \sum_{u=1}^d |x_{ou} - x_{cu}|$, $\ell_\infty(x_o, x_c) = \max_u |x_{ou} - x_{cu}|$, or direct difference-accumulate $\ell_2$ (immune to norm-dot cancellation), hold $b_{\text{reg}} \approx 4\text{--}8$ candidate vectors in 256-bit YMM registers (8 `float32` lanes per register on AVX2). Stream 8-dim chunks of $x_o$ once against all $b_{\text{reg}}$ candidates using branchless sign-bit clearing (`_mm256_andnot_ps` with `0x7fffffff`) + `_mm256_add_ps` / `_mm256_max_ps` / `_mm256_fmadd_ps`, fused directly with `float64` FastPAM1 `DeltaTD` updates across OpenMP/Numba parallel threads.
- **(b) Explicit Assumptions**: Coordinate vectors $X \in \mathbb{R}^{n \times d}$ with element-wise separable reductions ($\ell_1, \ell_\infty, \ell_2$, Huber).
- **(c) Asymptotic Time & Space Complexity**: $O(n^2 d / (\mathrm{SIMD\_width} \cdot P))$ per pass across $P$ cores; $O(nd + b_{\text{reg}} d)$ memory. Register reuse raises $\mathrm{AI}$ from $\sim 0.25$ to $\sim 2\text{ FLOP/byte}$ (memory-bandwidth bound at large $d$, beats SGEMM overhead at $d \le 8$).
- **(d) Objective Quality Guarantees / Trade-offs**: Exact metric evaluations with zero norm-dot cancellation.
- **(e) Critical Failure Modes, Edge Cases, & Key Bottlenecks**: Tail masking overhead when $d \bmod 8 \neq 0$; still $O(n^2 d)$ asymptotic scaling (cannot avoid quadratic scaling at large $n$ without coreset/bandit compression).

---

## 9. Master Comparison Matrix

| Family | Strategy | Metric Req. | Time Complexity | Space | Quality Guarantee | Critical Failure / Bottleneck |
|---|---|---|---|---|---|---|
| **1** | **Classic PAM** | Arbitrary $d$ | BUILD $O(kn^2 c_d)$; SWAP $O(k(n-k)n c_d)$/iter | $O(n^2)$ or $O(n+nd)$ | Exact $1$-swap ($\le 5\,\mathrm{OPT}_k$ metric); BUILD alone $\Omega(n)$ | $O(k)$ swap factor; $O(n^2)$ RAM wall |
| **1** | **FastPAM1 / FastPAM2** | Arbitrary $d$ | $O((n^2 + nk) c_d)$/iter (FP2: $\le k$ swaps/sweep) | $O(n^2)$ or $O(n+k+nd)$ | Bit-identical to PAM (FP1) / $1$-swap opt ($\le 5\,\mathrm{OPT}_k$) | $O(n^2)$ passes; L1d thrash $k>6\text{k}$; `f32` accum drift |
| **1** | **FasterPAM (+LAB)** | Arbitrary $d$ | LAB $O((k s_{\text{LAB}}^2 + k^2 s_{\text{LAB}})c_d)$; SWAP emp. $O(n^2 c_d)$ total | $O(n^2)$ or $O(n+k+nd)$ | PAM $1$-swap opt ($\le 5\,\mathrm{OPT}_k$ metric) | Sequential swaps ($b=1$) starve SIMD/GPU |
| **1** | **Batched-FasterPAM** | Arbitrary $d$ | $O((nb + nk)c_d)$/swap + $O(n^2 c_d)$ verify | $O(nd + b m_{\text{blk}})$ | PAM $1$-swap opt ($\le 5\,\mathrm{OPT}_k$ metric) | Stale batch if $b \gg k$; still $O(n^2)$ verify |
| **1** | **Park & Jun (2009)** | Arbitrary $d$ | Init $O(n^2 c_d)$; Iter $O((nk + \sum n_i^2)c_d)$ | $O(n^2)$ or $O(n+nd)$ | **Unbounded** ($\text{PAM}\subsetneq\text{PJ}$, ratio $\to\infty$) | Dense-cluster traps; $v_i$ mode collapse |
| **2** | **`trimed` 1-Medoid** | **Strict Metric** | $O(m^{3/2} c_d)$ low-$d$ exp.; $O(m^2 c_d)$ worst | $O(m)$ | **Exact $1$-medoid** | Corrupts non-metrics; $O(m^2)$ simplex/high-$d$ |
| **2** | **Elkan / Hamerly** | **Strict Metric** | $O(k^2 c_d + n)$ best; $O(nk c_d)$ worst | $O(nk)$ / $O(n)$ | Exact Voronoi assignment | Doesn't fix $O(n^2)$ swap/update bottleneck |
| **2** | **Ball/VP/Cover PAM** | **Strict Metric** | Build $O(n\ln n \cdot c_d)$; low-$d$ subquad, high-$d$ $O(n^2)$ | $O(n+nd)$ | Exact PAM $1$-swap opt | Requires $d_2^{\max}(B)$ prune; fails $d_{\text{eff}}\gtrsim 20$ |
| **3** | **$k$-Median ILP (HiGHS)** | Arbitrary $d$ | $\Theta(n^2)$ vars/cons; $\Omega(n^3)$ LP; exp. B&B | $\Theta(n^2)$ | **Global Exact $\mathrm{OPT}_k$** | Intractable $n \gtrsim 500$; duplicate symmetry |
| **3** | **Lagrangian Dual** | Arbitrary $d$ | $O(T_{\text{sub}} n^2 c_d)$ ($O(n)$ inner min) | $O(n^2)$ or $O(n)$ | Certified $\mathrm{LB} \le \mathrm{OPT}_{\mathrm{LP}} \le \mathrm{OPT}_k$ | Subgradient zig-zag; LP–ILP gap; $O(n^2)$ step |
| **4** | **CLARA** | Arbitrary $d$ | $O(s_{\text{draw}}(m_{\text{sub}}^2(k+T_{\text{sw}})+kn)c_d)$ | $O(m_{\text{sub}}^2 + n)$ | Heuristic (unbounded ratio) | $36.8\%$ small-cluster miss; weight bias; $k\ln k$ coupon |
| **4** | **CLARANS** | Arbitrary $d$ | $O(L_r(S_{\text{acc}}+M_{\max})n c_d)$ | $O(n+nd)$ | Heuristic (not $1$-swap opt) | Default $\Theta(kn^2)$ trap; capped $97.5\%$ stall |
| **5** | **BanditPAM / ++** | Bounded/sub-G $d$ | BUILD $O(kn\ln n \cdot c_d)$; SWAP $O(T_{\text{sw}} n \ln n \cdot c_d)$ (++) | $O(nk + n B_{\text{pic}})$ | PAM $1$-swap opt w.h.p. (if valid CI) | $\Theta(n^2)$ near-tie collapse; $447\times$ pilot miss; $\Omega(knB_0)$ BUILD |
| **6** | **Sensitivity Coreset** | **Strict Metric** | $O((nk + m^2 T_{\text{sw}})c_d)$; $m=\tilde{O}(k\epsilon^{-2}\ln n)$ | $O(nd + m^2)$ | $(1+\epsilon)$ strong coreset (all $C \subseteq X$) | $2\times$ trap if $C\subseteq W$; $m>n$ at $k\ge\sqrt{n}$; `Cost==0` |
| **6** | **Lightweight Coreset** | Metric / $D^2$ | $O((n + m^2 T_{\text{sw}})c_d)$ | $O(nd + m^2)$ | $(1+\epsilon)\mathrm{TD} + \epsilon\mathrm{Cost}_1$ | Additive $\epsilon n L$ blowup when $L \gg r$ |
| **7** | **$k$-means++ + Snap** | $\mathbb{R}^d$ ($\ell_2$) | $O(nkd T_{\text{iter}})$ | $O(nd+nk)$ | Heuristic for $\ell_2$ | $\ell_2^2$ $2\times$/split fail; $40\%$ bimodal fail; Elkan invalid |
| **7** | **Weiszfeld / Coord-Med** | $\mathbb{R}^d$ ($\ell_2$/$\ell_1$) | $O(nd T_W + rnd)$ ($\ell_2$); $O(rnd)$ ($\ell_1$) | $O(nd)$ | **$2$-approx** (typical $1+\epsilon$) | $2\times$ hollow shell; fixed-partition lock-in |
| **7** | **DS3 / FW / Sinkhorn** | Arbitrary $\mathbf{D}$ | $\Theta(n^2 T_{\text{iter}})$ | $\Theta(n^2)$ | Convex relaxation LB | Quadratic wall ($n \le 20\text{k}$); $\lambda$ tuning |
| **7** | **JL / FJLT / Nyström** | $\mathbb{R}^d$ ($\ell_2$ / PD) | $O(ndd')$ / $O(nd\ln d)$ | $O(nd')$ | $(1+\epsilon)$ $\ell_2$ distortion | $d'>d$ for $d\le 10^3$; $\ell_1$ non-embeddable |
| **7** | **HNSW / Medoid-$k_{\text{nn}}$** | Metric / Cos | Full $O(n\ln n)$; Medoid-$k_{\text{nn}}$ $O(k^2 + k_{\text{nn}} n)$ | $O(n M_{\text{ef}})$ / $O(k k_{\text{nn}})$ | Local heuristic | Full-$X$ build trap; teleport-swap blindness |
| **8** | **Mean-Centered SGEMM** | $\mathbb{R}^d$ ($\ell_2,\ell_2^2,\cos$) | $O(n^2 d / \text{TFLOPS})$ ($\mathrm{AI}\approx \frac{2bm_{\text{blk}}}{4(b+m_{\text{blk}})}$) | $O(nd+bm_{\text{blk}})$ | Exact distances (`f64` center; no center $\cos$) | Uncentered cancel $M/r\gtrsim u^{-1/2}$; low-$d$ BW |
| **8** | **AVX2/SIMD Kernels** | $\mathbb{R}^d$ ($\ell_1,\ell_\infty,\ell_2$) | $O(n^2 d / (\mathrm{SIMD}\cdot P))$ | $O(nd + b_{\text{reg}} d)$ | Exact distances (zero cancel) | Memory-BW bound ($\mathrm{AI}\sim 2$); $O(n^2 d)$ scaling |

---

## 10. Breakthrough Extensions (`docs/BREAKTHROUGH_THEORY.md`)

Building directly on the §0–§9 analysis above, `docs/BREAKTHROUGH_THEORY.md` develops four rigorous algorithmic pillars (Theorems 1–8) that break the primary bottlenecks across Regimes 1–3:

1. **Pillar 1 — `TriShell-FastPAM` (Theorems 1–3, advancing §1.2, §2.1, §2.3, §8.1)**:
   - **Theorem 1 ($p$-Power Metric Lift)**: Proves $\rho = d^{1/2}$ is an exact pseudometric on $\mathbb{R}^d$ (and strict metric on $S^{d-1}\cup\{0\}$) for both `"sqeuclidean"` and `"cosine"` (under deterministic zero-norm extension $d_{\cos}(0,0)=0, d_{\cos}(0,u)=1$), via explicit case analysis and isometric embedding $\Psi : S^{d-1}\cup\{0\} \to \mathbb{R}^{d+1}$, with `float64` half-chord $\rho$ mitigating angle cancellation near $\theta=0$.
   - **Theorem 2 (Shell-Envelope Pruning & `FastPAM1` Parity)**: Derives exact $p \in \{1, 2\}$ cluster zero-steal exclusion ($r_j \ge 2\rho_1^{\max}(C_j)$), non-straddling and straddling shell lower bounds $\mathrm{LB}_{\text{shell}}^{(p)}(S_{j,b}, r_j)$, 3-branch owner lower bounds $h_{i,b}^{\mathrm{LB}}(r_i)$, and a `tie_tol`-aware pruning rule guaranteeing **bit-exact `FastPAM1` swap parity** with `epsilon_tri` floating-point slack.
   - **Theorem 3 (Sub-Quadratic Sweep Complexity)**: Proves $O(n k(B + c_d) + \sum_j |C_j|^2 c_d)$ sweep complexity under $(3+\gamma)R_{\max}$ and $(2+(1+\beta_w)^{1/p}+\gamma)R_{\max}$ separation (explicitly tightening past $(2+\gamma)R_{\max}$), plus $O(nk + n \cdot 2^{O(D_{\text{doub}}\log(1/\kappa))} + \sum_j s_{\text{core}}|C_j|)$ (simplifying to $O(nk + n \cdot 2^{O(D_{\text{doub}})})$ for fixed constant $\kappa = \Theta(1)$ and $s_{\text{core}} = O(2^{O(D_{\text{doub}})})$) intra-cluster landmark complexity in $\kappa$-unique-core doubling spaces and graceful $\gamma \le 0$ fallback. Paired with `cosine` SIMD/GEMM fusion (`_METRIC_CODES["cosine"] = 4`) and a batched small-cluster ($m_j \le 512$) 1-medoid kernel.

2. **Pillar 2 — `CV-Bandit++` (Theorems 4–5, advancing §5.1)**:
   - **Theorem 4 (Non-Positive Control Variate & Range Collapse)**: Decomposes $\Delta\mathrm{TD}(m_i, x_c) = \Delta\mathrm{TD}^{-m_i} + \sum w_o \psi_o(i, x_c)$ with $\psi_o \le 0$ and pairs it with a $d_2$-matched Horvitz–Thompson mixture ($p_o$, $\alpha_o \le 3$) under Assumption (A3) (arbitrary non-metric/asymmetric $d$). This unconditionally collapses the Empirical Bernstein range from $\Omega(L)$ to $R_i \le 3\overline{d_2}$ while preserving $O(1)$ lazy virtual-arm updates without subtractive cancellation.
   - **Theorem 5 (Anytime-Valid Confidence Sequence)**: Replaces fixed-horizon $\delta/(k n^2)$ with geometric-epoch anytime Maurer–Pontil confidence bounds ($\delta'_r = \frac{6\delta}{\pi^2 N_{\text{arm}} r^2}$, $L_r = \ln(4/\delta'_r)$), proving $(\epsilon_{\text{EB}}, \delta)$-$1$-swap optimality and sharp variance-adaptive sample complexity alongside `tie_budget` top-$q$ exact verification.

3. **Pillar 3 — `DualBridge-Medoids` (Theorems 6–7, advancing §3.2, §6.1)**:
   - **Theorem 6 (Boosted Bipartite Coreset)**: Boosts weighted $D^1$/$D^2$-seeding over $r = \lceil \log_2(2/\delta) \rceil$ draws (with zero-OPT equivalence-class handling), establishes weighted $(1+\epsilon)$ strong coreset bounds and weight-rescaling stability for both (A1) and (A2), and proves Bipartite PAM over $(W, X)$ ($\mathcal{C} = X$) achieves $\gamma \frac{1+\epsilon}{1-\epsilon}\mathrm{OPT}_k$ ($\gamma = 5$ for A1, $81$ for A2), eliminating the $2\times$ discrete-center trap.
   - **Theorem 7 (Coreset-to-Full-Space Duality Gap)**: Proves weak-duality full-space certificates distinguishing facility pool $\mathcal{C} = X$ ($\frac{r_w L^{(X)}}{1+\epsilon} \le \mathrm{OPT}_k(X)$) from $O(m^2)$ pure-$W$ $\mathcal{C} = W$ ($\frac{r_w L^{(W)}}{2^p(1+\epsilon)} \le \mathrm{OPT}_k(X)$), upgraded via a single $O(m n c_d)$ pass and $S_k(\lambda)$ multi-medoid escape.

4. **Pillar 4 — `SplitMerge-HighK` (Theorem 8, advancing §7.2, §7.5)**:
   - **Theorem 8 (Teleport Optimality & Exact $r \le 2$ Snap)**: Proves $\Delta\mathrm{TD}(m_i, x_c) \le \Delta\mathrm{TD}^{-m_i} - \mathrm{Gain}_{\text{split}}(x_c)$ unconditionally for both inter-cluster teleports ($i \neq n_1(c)$) and intra-cluster relocations ($i = n_1(c)$), yielding fixed-point bound $\max_{x_c} \mathrm{Gain}_{\text{split}}(x_c) \le \min_i \Delta\mathrm{TD}^{-m_i} + \tau$. Also proves $O(|C_j| d)$ exact $r=1$ snapping for `"sqeuclidean"` and zero-norm-safe $r \le 2$ snapping for `"cosine"`.
