"""Comprehensive unit test suite for fold-codegen (FOLD-Silicon)."""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fold_codegen.ast import Add, Const, Div, FMA, Mul, Neg, Sub, Var, count_flops
from fold_codegen.cert_lean import emit_lean4_certificate
from fold_codegen.compiler import compile_expressions
from fold_codegen.cse import CSEOptimizer
from fold_codegen.emitter_cpp import emit_cpp_header
from fold_codegen.emitter_cuda import emit_cuda_header
from fold_codegen.horner import polynomial_to_horner_fma


def test_ast_evaluation():
  x = Var("x")
  y = Var("y")
  expr = (x * y + Const(5)) / (x - Const(2))
  env = {"x": 4.0, "y": 3.0}
  # (4*3 + 5) / (4 - 2) = 17 / 2 = 8.5
  assert expr.eval(env) == pytest.approx(8.5)


def test_flop_counting():
  x = Var("x")
  expr = x * x + x
  stats = count_flops(expr)
  assert stats["mul"] == 1
  assert stats["add_sub"] == 1
  assert stats["total"] == 2


def test_cse_optimizer():
  x = Var("x")
  y = Var("y")
  sub = x * y + Const(1)
  e1 = sub * Const(2)
  e2 = sub + Const(3)

  opt = CSEOptimizer(prefix="t")
  assignments, simplified = opt.optimize([e1, e2], min_occurrences=2, fuse_fma=False)

  assert len(assignments) >= 1
  assert assignments[0][0] == "t0"


def test_fma_fusion():
  x = Var("x")
  y = Var("y")
  z = Var("z")
  e = x * y + z

  opt = CSEOptimizer()
  _, simplified = opt.optimize([e], min_occurrences=2, fuse_fma=True)
  assert isinstance(simplified[0], FMA)
  assert simplified[0].eval({"x": 2.0, "y": 3.0, "z": 4.0}) == pytest.approx(10.0)


def test_horner_polynomial():
  # P(x) = 2*x^2 + 3*x + 4
  coeffs = [4.0, 3.0, 2.0]
  poly_expr = polynomial_to_horner_fma(coeffs, "x")
  # P(2) = 2*(4) + 3*(2) + 4 = 18
  assert poly_expr.eval({"x": 2.0}) == pytest.approx(18.0)


def test_compiler_pipeline_robotics():
  q1, q2 = Var("q1"), Var("q2")
  common = q1 * q2 + Const(10)
  x = common * q1
  y = common * q2

  kernel = compile_expressions("ik_2d", [("x", x), ("y", y)])
  stats = kernel.stats()

  assert stats["raw_flops"] > stats["optimized_flops"]
  assert stats["n_intermediates"] >= 1

  # Numerical parity
  test_env = {"q1": 1.5, "q2": 2.5}
  res = kernel.eval(test_env)
  common_val = 1.5 * 2.5 + 10.0
  assert res["x"] == pytest.approx(common_val * 1.5)
  assert res["y"] == pytest.approx(common_val * 2.5)


def test_emit_cpp_and_cuda():
  x, y = Var("x"), Var("y")
  kernel = compile_expressions("simple_op", [("out", x * y + x)])

  cpp_code = emit_cpp_header(kernel)
  assert "namespace fold_silicon" in cpp_code
  assert "inline simple_opOutput evaluate_simple_op" in cpp_code
  assert "std::fma" in cpp_code

  cuda_code = emit_cuda_header(kernel)
  assert "__device__ __forceinline__ void evaluate_simple_op_device" in cuda_code
  assert "__global__ void evaluate_simple_op_kernel" in cuda_code


def test_emit_lean4_certificate(tmp_path):
  x, y = Var("x"), Var("y")
  kernel = compile_expressions("test_lean", [("res", x * y + Const(3))])

  lean_code = emit_lean4_certificate(kernel)
  assert "theorem test_lean_res_sound" in lean_code

  # Validate against Lean 4 compiler via lake env
  fpath = str(tmp_path / "CertTest.lean")
  with open(fpath, "w", encoding="utf-8") as f:
    f.write(lean_code)

  lake_exe = os.path.expanduser(r"~\.elan\bin\lake.exe")
  fold_lean_dir = r"C:\Users\yoges\dmoen-core\fold-lean"
  if os.path.exists(lake_exe) and os.path.exists(fold_lean_dir):
    r = subprocess.run([lake_exe, "env", "lean", fpath], capture_output=True, text=True, cwd=fold_lean_dir, timeout=30)
    assert r.returncode == 0, f"Lean certification failed:\n{r.stdout}\n{r.stderr}"


def test_fold_rational_pfd_bridge():
  import sympy as sp
  from fold_codegen import compile_rational_pfd, emit_cpp_header

  s, w = sp.symbols("s w")
  forms = [
      ("H1", s - 1),
      ("H2", s + w - 2),
      ("H3", 2 * s - w + 1),
  ]
  # Numerator degree 2 over (H1 * H2 * H3)
  num1 = s**2 + 3 * s * w - w**2 + 5
  num2 = 2 * s**2 - s * w + 7
  kernel = compile_rational_pfd(
      "mimo_nbc_pfd",
      [("y1", num1, forms, (1, 1, 1)), ("y2", num2, forms, (1, 1, 1))],
      vars_z=[s, w],
  )
  env = {"s": 3.5, "w": 1.25}
  res = kernel.eval(env)
  denom = (3.5 - 1.0) * (3.5 + 1.25 - 2.0) * (2 * 3.5 - 1.25 + 1.0)
  exp1 = (3.5**2 + 3 * 3.5 * 1.25 - 1.25**2 + 5) / denom
  exp2 = (2 * 3.5**2 - 3.5 * 1.25 + 7) / denom
  assert abs(res["y1"] - exp1) < 1e-12
  assert abs(res["y2"] - exp2) < 1e-12
  cpp = emit_cpp_header(kernel)
  assert "std::fma" in cpp


def test_fold_symbolic_matrix_inverse_5x5():
  from fold_codegen import compile_symbolic_matrix_inverse, Var, Const, emit_cpp_header

  # 5x5 symbolic symmetric positive-definite-like matrix
  mat = []
  env = {}
  for i in range(5):
    row = []
    for j in range(5):
      if i == j:
        v = Var(f"d{i}")
        env[f"d{i}"] = 10.0 + i
        row.append(v)
      elif abs(i - j) == 1:
        k = min(i, j)
        v = Var(f"c{k}")
        env[f"c{k}"] = 1.5 + 0.2 * k
        row.append(v)
      else:
        row.append(Const(0.25 if (i + j) % 2 == 0 else -0.15))
    mat.append(row)

  kernel = compile_symbolic_matrix_inverse("inv_5x5", mat)
  stats = kernel.stats()
  assert stats["optimized_divisions"] == 1  # Single inv_det division!
  assert stats["fma_count"] > 0

  res = kernel.eval(env)
  # Verify M * M^-1 == I_5
  m_num = [[mat[i][j].eval(env) for j in range(5)] for i in range(5)]
  inv_num = [[res[f"inv_{i}_{j}"] for j in range(5)] for i in range(5)]
  for i in range(5):
    for j in range(5):
      dot = sum(m_num[i][k] * inv_num[k][j] for k in range(5))
      target = 1.0 if i == j else 0.0
      assert abs(dot - target) < 1e-12

  cpp = emit_cpp_header(kernel)
  assert "inv_5x5" in cpp

