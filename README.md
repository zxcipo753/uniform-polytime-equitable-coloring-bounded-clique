# Uniform Polynomial-Time Equitable Coloring for Bounded-Clique Graphs at Exact Maximum-Degree and Ore Thresholds

**Authors:** Peiwei Wu, Qian Peng (corresponding author: `qianpeng@student.unimelb.edu.au`)  
**Zenodo DOI (all versions):** `10.5281/zenodo.25154441`

## Overview

This repository accompanies the preprint *Uniform Polynomial-Time Equitable Coloring for Bounded-Clique Graphs at Exact Maximum-Degree and Ore Thresholds* (`main.tex`, `main.pdf`) and its standalone exact-arithmetic verification suite (`verify.py`).

### Main Results

1. **Uniform Polynomial-Time Equitable Coloring at $\Delta(G) \le r$ for Bounded Clique Number (Theorem 1.1):**
   For every fixed clique bound $w \ge 2$, a deterministic algorithm on all finite simple graphs $G$ with $\omega(G) \le w$ and all input palette sizes $r \ge 3$ with $\Delta(G) \le r$ either constructs an equitable $r$-coloring or returns a verifiable certificate of nonexistence in $O_w((1+n)^{c_w})$ word operations, with exponent $c_w$ completely independent of both $r$ and $n/r$. In particular, a single absolute exponent suffices on all triangle-free graphs ($w = 2$). The algorithm couples a movable-quota integer potential cut with at most one shared color class, an exact exceptional-child rerounding lemma, a recursion tree of at most $2r - 1$ nodes, and a fixed-palette base solver.

2. **Uniform Polynomial-Time Ore-Degree Extension (Theorem 1.2):**
   For fixed $w \ge 2$, $\omega(G) \le w$, $\Theta(G) \le 2r$, $r \ge \max\{w+2, 7\}$, and $n = rs$ ($s \ge 3$), peeling the independent set $U = H_+ \cup J$ (vertices of degree $> r$ together with a greedy maximal independent set of degree-$r$ vertices) reduces the problem to Theorem 1.1 whenever $|U| \le s$ and either $|U| = s$ or $|V(G) \setminus N[U]| \ge (r-1)(s - |U|)$. For sufficiently large $r = r(w)$, $|U| \le s/3$ alone suffices. An explicit connected dense family demonstrates applicability at arbitrarily large degree excess $\Delta(G) - r$.

3. **Clique-Unrestricted Uniform Balanced Split (Theorem 1.3):**
   For all $r \ge 7$, $n > 2r$, $\Delta(G) \le r$, and $K_{r+1}$-free graphs (without any additional clique bound, including graphs with $\alpha(G) = n/r$), a deterministic algorithm with an absolute polynomial exponent finds a partition $(A, B)$, positive quotas $a + b = r$ with $\min\{a(a+1), b(b+1)\} > r/16$, and an independent reservation $M \subseteq A$ controlling all internal degrees and residual candidate pools.

4. **Sharp Structural Obstructions at Unrestricted Clique Number (Theorem 1.4):**
   Three explicit families of connected equitably $r$-colorable graphs at $\Delta(G) = r$, $\Theta(G) = 2r$ localize the barrier to unrestricted uniform polynomiality: (i) $r$-regular parents at integral cuts of potential $\Theta(r^2)$ with two impossible $K_{q+1}$-containing children; (ii) cuts at offset $p = 1$ with $K_{a+1}$-free sides and unique maximal reservation where no independent extension meets the residual demand; and (iii) for every $r = 4p$ ($p \ge 2$), strict local maxima with internal degrees at most $2p - 1$ and empty reservation where every equal $r$-coloring requires at least $p = r/4$ shared color classes (attained with equality).

## Files

- `main.tex` — Complete LaTeX manuscript source.
- `main.pdf` — Compiled manuscript PDF.
- `verify.py` — Standalone Python 3 verification suite using exact integer and rational arithmetic only (no external packages, no floating-point arithmetic, 107 named checks `NC-01` through `NC-107`).
- `CITATION.cff` / `.zenodo.json` — Structured citation and deposit metadata.

## Reproducing the Verification Suite

```bash
python3 -W error -I -B verify.py --mode full
```

Additional modes supported: `--mode quick`, `--mode adversarial`, `--mode self-test`.

To recompile the manuscript:

```bash
tectonic main.tex
```

## License

The manuscript (`main.tex`, `main.pdf`) is licensed under CC BY 4.0. The verification code (`verify.py`) is released under the MIT License (see `LICENSE`).
