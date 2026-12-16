# fold-codegen (FOLD-Silicon)

A certified Symbolic-to-Silicon compiler that compiles complex mathematical specifications (robotics inverse kinematics, MIMO control, DSP transfer functions) into branch-free, zero-allocation C++20 and CUDA kernels paired with **Lean 4** zero-trust formal proof certificates.

---

## Why FOLD-Silicon?

Engineers in aerospace, robotics, digital signal processing, and quantitative finance frequently develop high-level symbolic models (coupled rational transfer functions, Jacobians, and inverse dynamics). Moving these models to silicon microcontrollers, FPGAs, and GPUs presents critical trade-offs:

- **Computer Algebra Codegen (SymPy, Mathematica):** Produces bloated expressions with redundant divisions, high latency, and severe floating-point cancellation.
- **Iterative Numerical Loops (Newton-Raphson, LM):** Diverge near singularities and introduce non-deterministic latency jitter into real-time control loops.

**FOLD-Silicon** provides an exact, certified closed-form compiler:
1. **Multi-Target Greedy CSE:** Eliminates redundant subexpressions and minimizes memory traffic.
2. **Hardware FMA Chaining & Horner Factorization:** Fuses `(a * b) + c` operations into single-cycle hardware `std::fma` instructions.
3. **Branch-Free, Zero-Allocation C++20 & CUDA Output:** Emits clean, dependency-free `.hpp` headers and `.cuh` device kernels with `#pragma omp simd` batch evaluation.
4. **Lean 4 Zero-Trust Equivalence Certificates:** Automatically emits Lean 4 proof certificates verifying that the emitted C++ computation sequence algebraically equals the original symbolic specification over `Rat`.

---

## Measured Benchmark

Measured locally on `benchmarks/bench_robotics.py`:

| Benchmark Problem | Domain | Raw FLOPs | Silicon FLOPs | Hardware FMAs | Compile Time | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **6-DOF Robot IK / Jacobian** | Robotics / Dynamics | 40 FLOPs | **25 FLOPs** (1.6x) | **10 FMAs** | **`1.44 ms`** | Measured (`99` lines C++20, `76` lines CUDA) |

*(Note: `fold-codegen` is currently an early prototype implementing greedy multi-target DAG CSE, FMA fusion, Horner factorization, C++20/CUDA emission, and Lean 4 certificate generation. Integration with `fold-mb`'s `nbc_pfd`/`fold_det` and `g++ -O3` / SymPy `ccode` head-to-head benchmarks are planned next steps.)*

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
