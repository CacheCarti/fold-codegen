"""Head-to-head SOTA Benchmark: fold-codegen (FOLD DAG + NBC-PFD + FMA) vs SymPy ccode."""

import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sympy as sp

from fold_codegen import (
    Const,
    Var,
    compile_rational_pfd,
    compile_symbolic_matrix_inverse,
    emit_cpp_header,
)
from fold_codegen.ast import count_flops


def _make_sym_matrix(n: int):
  """Create a parametric n x n symbolic matrix (diagonal + off-diagonal couplings)."""
  mat_expr = []
  mat_sym = []
  vars_dict = {}
  for i in range(n):
    row_e = []
    row_s = []
    d_name = f"d{i}"
    d_sym = sp.Symbol(d_name)
    vars_dict[d_name] = 10.0 + 1.5 * i
    for j in range(n):
      if i == j:
        row_e.append(Var(d_name))
        row_s.append(d_sym)
      elif abs(i - j) == 1:
        c_name = f"c{min(i, j)}"
        c_sym = sp.Symbol(c_name)
        vars_dict[c_name] = 1.2 + 0.15 * min(i, j)
        row_e.append(Var(c_name))
        row_s.append(c_sym)
      else:
        val = 0.25 if (i + j) % 2 == 0 else -0.15
        row_e.append(Const(val))
        row_s.append(sp.Rational(1, 4) if (i + j) % 2 == 0 else sp.Rational(-3, 20))
    mat_expr.append(row_e)
    mat_sym.append(row_s)
  return mat_expr, sp.Matrix(mat_sym), vars_dict


def bench_matrix_inverse(n: int = 5) -> None:
  mat_expr, mat_sym, env = _make_sym_matrix(n)

  # 1. fold-codegen (Memoized Sub-Minor DAG + FMA)
  t0 = time.perf_counter()
  k_fold = compile_symbolic_matrix_inverse(f"inv_{n}x{n}", mat_expr)
  t_fold = time.perf_counter() - t0
  st_fold = k_fold.stats()
  cpp_fold = emit_cpp_header(k_fold)

  # 2. SymPy Matrix.inv() + cse() + ccode()
  t0 = time.perf_counter()
  inv_sym = mat_sym.inv()
  flat_exprs = [inv_sym[i, j] for i in range(n) for j in range(n)]
  repls, red = sp.cse(flat_exprs, symbols=sp.numbered_symbols("s_"))
  t_sympy = time.perf_counter() - t0
  sympy_ops = sum(sp.count_ops(rhs) for _, rhs in repls) + sum(sp.count_ops(e) for e in red)

  print(f"\n[Symbolic {n}x{n} Matrix Inverse]")
  print(
      f"  fold-codegen: compile={t_fold*1000:.2f}ms | ops={st_fold['optimized_flops']} "
      f"(divs={st_fold['optimized_divisions']}, fma={st_fold['fma_count']})"
  )
  print(
      f"  SymPy inv+cse: compile={t_sympy*1000:.2f}ms | ops={sympy_ops} | tmps={len(repls)}"
  )

  # Compile & benchmark with g++ -O3 if available
  import shutil
  gpp = shutil.which("g++")
  if gpp is None:
    print("  (g++ not found locally — run on Linux/GCP Xeon for native -O3 -mfma execution)")
    return
  with tempfile.TemporaryDirectory() as tmpd:
    sym_code_lines = [
        "#pragma once",
        "#include <cmath>",
        f"void sympy_inv_{n}x{n}(" + ", ".join(f"double {v}" for v in k_fold.input_vars) + ", double* out) {",
    ]
    for sym_v, rhs in repls:
      sym_code_lines.append(f"  const double {sym_v} = {sp.ccode(rhs)};")
    for idx, r in enumerate(red):
      sym_code_lines.append(f"  out[{idx}] = {sp.ccode(r)};")
    sym_code_lines.append("}")

    with open(os.path.join(tmpd, "fold_k.hpp"), "w") as f:
      f.write(cpp_fold)
    with open(os.path.join(tmpd, "sympy_k.hpp"), "w") as f:
      f.write("\n".join(sym_code_lines))

    args_call = ", ".join(f"{env[v]} + 1e-9 * iter" for v in k_fold.input_vars)
    struct_assign = "; ".join(f"in.{v} = {env[v]} + 1e-9 * iter" for v in k_fold.input_vars)
    main_cpp = f"""
#include <chrono>
#include <cstdio>
#include <cmath>
#include "fold_k.hpp"
#include "sympy_k.hpp"

int main() {{
  const int NITER = 2000000;
  double sink1 = 0.0, sink2 = 0.0;
  double out_sym[{n*n}];
  fold_silicon::inv_{n}x{n}Input in;

  auto t0 = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter < NITER; ++iter) {{
    {struct_assign};
    auto r = fold_silicon::evaluate_inv_{n}x{n}(in);
    sink1 += r.inv_0_0 + r.inv_{n-1}_{n-1};
  }}
  auto t1 = std::chrono::high_resolution_clock::now();

  auto t2 = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter < NITER; ++iter) {{
    sympy_inv_{n}x{n}({args_call}, out_sym);
    sink2 += out_sym[0] + out_sym[{n*n - 1}];
  }}
  auto t3 = std::chrono::high_resolution_clock::now();

  double ns_fold = std::chrono::duration<double, std::nano>(t1 - t0).count() / NITER;
  double ns_sym = std::chrono::duration<double, std::nano>(t3 - t2).count() / NITER;
  std::printf("C++ -O3 Runtime: fold=%.2f ns/eval | sympy=%.2f ns/eval | speedup=%.2fx | diff=%.2e\\n",
              ns_fold, ns_sym, ns_sym / ns_fold, std::abs(sink1 - sink2));
  return 0;
}}
"""
    main_path = os.path.join(tmpd, "bench.cpp")
    exe_path = os.path.join(tmpd, "bench")
    with open(main_path, "w") as f:
      f.write(main_cpp)
    comp = subprocess.run([gpp, "-O3", "-std=c++20", "-march=native", "-mfma", main_path, "-o", exe_path], capture_output=True, text=True)
    if comp.returncode == 0:
      run = subprocess.run([exe_path], capture_output=True, text=True)
      print(" ", run.stdout.strip())
    else:
      print("  (g++ skipped:", comp.stderr.splitlines()[0] if comp.stderr else "not found", ")")


def bench_nbc_pfd() -> None:
  x, y, z = sp.symbols("x y z")
  forms = [
      ("H1", x - 1),
      ("H2", y - 2),
      ("H3", x + y - 3),
      ("H4", x - z + 1),
      ("H5", y + 2 * z - 4),
  ]
  num = (x + 2 * y - z + 3) ** 4
  denom = sp.Integer(1)
  for _, f in forms:
    denom *= f

  t0 = time.perf_counter()
  k_fold = compile_rational_pfd("nbc_3v_5h", [("out", num, forms, (1, 1, 1, 1, 1))], [x, y, z])
  t_fold = time.perf_counter() - t0
  st = k_fold.stats()

  t0 = time.perf_counter()
  repls, red = sp.cse([sp.expand(num) / sp.expand(denom)], symbols=sp.numbered_symbols("s_"))
  t_sym = time.perf_counter() - t0
  sym_ops = sum(sp.count_ops(rhs) for _, rhs in repls) + sum(sp.count_ops(e) for e in red)

  print("\n[3-Var 5-Hyperplane Degree-4 Rational Amplitude]")
  print(f"  fold-codegen (NBC-PFD): compile={t_fold*1000:.2f}ms | ops={st['optimized_flops']} (fma={st['fma_count']}, divs={st['optimized_divisions']})")
  print(f"  SymPy expanded+cse:     compile={t_sym*1000:.2f}ms | ops={sym_ops}")

  import shutil
  gpp = shutil.which("g++")
  if gpp is None:
    return
  cpp_fold = emit_cpp_header(k_fold)
  with tempfile.TemporaryDirectory() as tmpd:
    sym_lines = [
        "#pragma once",
        "#include <cmath>",
        "double sympy_nbc(double x, double y, double z) {",
    ]
    for sv, rhs in repls:
      sym_lines.append(f"  const double {sv} = {sp.ccode(rhs)};")
    sym_lines.append(f"  return {sp.ccode(red[0])};")
    sym_lines.append("}")
    with open(os.path.join(tmpd, "fold_nbc.hpp"), "w") as f:
      f.write(cpp_fold)
    with open(os.path.join(tmpd, "sym_nbc.hpp"), "w") as f:
      f.write("\n".join(sym_lines))
    main_cpp = """
#include <chrono>
#include <cstdio>
#include <cmath>
#include "fold_nbc.hpp"
#include "sym_nbc.hpp"

int main() {
  const int NITER = 5000000;
  double s1 = 0.0, s2 = 0.0;
  auto t0 = std::chrono::high_resolution_clock::now();
  fold_silicon::nbc_3v_5hInput in;
  in.y = 5.1;
  in.z = 1.3;
  for (int i = 0; i < NITER; ++i) {
    in.x = 4.2 + 1e-7 * i;
    auto r = fold_silicon::evaluate_nbc_3v_5h(in);
    s1 += r.out;
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  auto t2 = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < NITER; ++i) {
    s2 += sympy_nbc(4.2 + 1e-7 * i, 5.1, 1.3);
  }
  auto t3 = std::chrono::high_resolution_clock::now();
  double ns1 = std::chrono::duration<double, std::nano>(t1 - t0).count() / NITER;
  double ns2 = std::chrono::duration<double, std::nano>(t3 - t2).count() / NITER;
  std::printf("C++ -O3 Runtime: fold=%.2f ns/eval | sympy=%.2f ns/eval | speedup=%.2fx | diff=%.2e\\n",
              ns1, ns2, ns2 / ns1, std::abs(s1 - s2));
  return 0;
}
"""
    mp = os.path.join(tmpd, "bench_nbc.cpp")
    ep = os.path.join(tmpd, "bench_nbc")
    with open(mp, "w") as f:
      f.write(main_cpp)
    c = subprocess.run([gpp, "-O3", "-std=c++20", "-march=native", "-mfma", mp, "-o", ep], capture_output=True, text=True)
    if c.returncode == 0:
      r = subprocess.run([ep], capture_output=True, text=True)
      print(" ", r.stdout.strip())


if __name__ == "__main__":
  print("=" * 78)
  print("FOLD-Codegen vs SymPy SOTA Benchmark")
  print("=" * 78)
  bench_matrix_inverse(4)
  bench_matrix_inverse(5)
  bench_matrix_inverse(6)
  bench_nbc_pfd()
