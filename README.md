# fold-codegen (FOLD-Silicon)

A certified Symbolic-to-Silicon compiler that compiles complex mathematical specifications (robotics inverse kinematics, MIMO control, DSP transfer functions) into branch-free, zero-allocation C++20 and CUDA kernels paired with **Lean 4** zero-trust formal proof certificates.

---

## Why FOLD-Silicon?

Engineers in aerospace, robotics, digital signal processing, and quantitative finance frequently develop high-level symbolic models (coupled rational transfer functions, Jacobians, and inverse dynamics). Moving these models to silicon microcontrollers, FPGAs, and GPUs presents critical trade-offs:

- **Computer Algebra Codegen (SymPy, Mathematica):** Produces bloated expressions with redundant divisions, high latency, and severe floating-point cancellation.
- **Iterative Numerical Loops (Newton-Raphson, LM):** Diverge near singularities and introduce non-deterministic latency jitter into real-time control loops.

**FOLD-Silicon** provides an exact, certified closed-form compiler powered by `fold-mb`:
1. **FOLD Algebraic Simplification (`fold_bridge.py`):**
   - **NBC Partial Fraction Decomposition (`fold_mb.nbc_pfd`):** Decomposes coupled multivariate rational transfer functions into shared simple hyperplane reciprocals $1/H_j(z)$, eliminating redundant denominator polynomial multiplications and divisions.
   - **Memoized Minor-DAG Matrix Inversion:** Compiles symbolic $n\times n$ matrix inverses via shared $\binom{n}{k}^2$ sub-minors (`inv_det = 1.0 / det`, **1 division total** instead of $n^2$ divisions and $O(n!)$ Leibniz blowup).
2. **Multi-Target Greedy CSE & Hardware FMA Chaining:** Eliminates redundant subexpressions and fuses `(a * b) + c` operations into single-cycle hardware `std::fma` instructions.
3. **Branch-Free, Zero-Allocation C++20 & CUDA Output:** Emits clean, dependency-free `.hpp` headers and `.cuh` device kernels with `#pragma omp simd` batch evaluation.
4. **Lean 4 Zero-Trust Equivalence Certificates:** Automatically emits Lean 4 proof certificates verifying that the emitted C++ computation sequence algebraically equals the original symbolic specification over `Rat`.

---

## Head-to-Head SOTA Benchmark (`fold-codegen` vs `SymPy 1.14.0` + `g++ -O3 -mfma`)

Measured live on GCP `c2-standard-8` (Intel Xeon @ 3.10 GHz, `g++ -O3 -std=c++20 -march=native -mfma`, `benchmarks/bench_sota_vs_sympy.py`, 2M–5M evaluations per benchmark):

| Benchmark Problem | Metric | `fold-codegen` (FOLD DAG / NBC) | `SymPy 1.14.0` (`inv+cse` / `cse`) | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **Symbolic $4\times 4$ Matrix Inverse** | Compile time / FLOPs | **`0.43 ms`** / **149** (1 div, 52 FMAs) | `81.37 ms` / 185 | **189× compile** |
| **Symbolic $4\times 4$ Matrix Inverse** | **C++ `-O3` Runtime** | **`20.61 ns/eval`** (`diff = 0.00e+00`) | `33.75 ns/eval` | **1.64× runtime** |
| **Symbolic $5\times 5$ Matrix Inverse** | Compile time / FLOPs | **`1.13 ms`** / **445** (1 div, 163 FMAs) | `236.11 ms` / 761 | **209× compile** |
| **Symbolic $5\times 5$ Matrix Inverse** | **C++ `-O3` Runtime** | **`55.01 ns/eval`** (`diff = 5.82e-11`) | `160.10 ns/eval` | **2.91× runtime** |
| **Symbolic $6\times 6$ Matrix Inverse** | Compile time / FLOPs | **`2.69 ms`** / **1,221** (1 div, 466 FMAs) | `2,124.82 ms` / 3,662 | **790× compile** |
| **Symbolic $6\times 6$ Matrix Inverse** | **C++ `-O3` Runtime** | **`149.14 ns/eval`** (`diff = 5.82e-11`) | `897.59 ns/eval` | **6.02× runtime** |
| **3-Var 5-Hyperplane Deg-4 Rational** | FLOPs / **C++ `-O3` Runtime** | **92 ops (32 FMAs)** / **`24.36 ns/eval`** | 162 ops / `66.25 ns/eval` | **2.72× runtime** |
| **6-DOF Robot IK / Jacobian** | Compile / FLOP reduction | **`1.44 ms`** / **25 FLOPs** (from 40) | — | **1.60× FLOPs** |

---

## Quick Start

### Installation

```bash
git clone https://github.com/CacheCarti/fold-codegen.git
cd fold-codegen
pip install -e .
```

### Run Benchmarks

```bash
fold-codegen bench
```

---

## Python API Example

```python
from fold_codegen import (
    Var,
    Const,
    compile_expressions,
    emit_cpp_header,
    emit_cuda_header,
    emit_lean4_certificate,
)

# Define symbolic specifications:
q1, q2 = Var("q1"), Var("q2")
l1, l2 = Var("l1"), Var("l2")

x_pos = l1 * q1 + l2 * (q1 * q2)
y_pos = l1 * q2 - l2 * (q1 * q2)

# Compile into an optimized DAG kernel:
kernel = compile_expressions("robot_2d", [("x", x_pos), ("y", y_pos)])
print(kernel.stats())

# Emit standalone C++20 header:
cpp_header = emit_cpp_header(kernel)
with open("robot_2d.hpp", "w") as f:
  f.write(cpp_header)

# Emit CUDA device kernel:
cuda_header = emit_cuda_header(kernel)
with open("robot_2d.cuh", "w") as f:
  f.write(cuda_header)

# Emit Lean 4 proof certificate:
lean_cert = emit_lean4_certificate(kernel)
with open("Robot2DCert.lean", "w") as f:
  f.write(lean_cert)
```

---

## Repository Structure

```text
fold-codegen/
├── pyproject.toml              # Package configuration
├── README.md                   # Documentation & benchmarks
├── fold_codegen/
│   ├── __init__.py             # Module exports
│   ├── ast.py                  # Computational DAG AST nodes & FLOP counter
│   ├── cse.py                  # Greedy Common Subexpression Elimination & FMA fusion
│   ├── horner.py               # Horner polynomial factorization & FMA chaining
│   ├── compiler.py             # Compiler pipeline & CompiledKernel container
│   ├── emitter_cpp.py          # Standalone C++20 header generator
│   ├── emitter_cuda.py         # Standalone CUDA device kernel generator
│   ├── cert_lean.py            # Lean 4 zero-trust proof certificate emitter
│   └── cli.py                  # CLI entrypoint `fold-codegen`
├── benchmarks/
│   └── bench_robotics.py       # 6-DOF robotics and MIMO control benchmarks
└── tests/
    └── test_fold_codegen.py    # Pytest test suite
```

## License

MIT License. Related projects: [fold-mb](https://github.com/CacheCarti/fold-mb), [fold-lean](https://github.com/CacheCarti/fold-lean), and [fold-zk](https://github.com/CacheCarti/fold-zk).
