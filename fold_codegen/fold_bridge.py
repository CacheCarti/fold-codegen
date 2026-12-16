"""FOLD-mb integration bridge: NBC partial fractions and memoized minor-DAG matrix inversion."""

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .ast import Add, Const, Div, Expr, FMA, Mul, Neg, Sub, Var
from .compiler import CompiledKernel, compile_expressions

_FOLD_MB_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "fold-mb")
)
if os.path.isdir(_FOLD_MB_ROOT) and _FOLD_MB_ROOT not in sys.path:
  sys.path.append(_FOLD_MB_ROOT)


def sympy_to_expr(sym_expr: Any) -> Expr:
  """Convert a SymPy expression into a fold_codegen.ast.Expr."""
  import sympy as sp

  if isinstance(sym_expr, (int, float)):
    return Const(sym_expr)
  if isinstance(sym_expr, sp.Integer):
    return Const(int(sym_expr))
  if isinstance(sym_expr, sp.Rational):
    from fractions import Fraction
    if int(sym_expr.q) == 1:
      return Const(int(sym_expr.p))
    return Const(Fraction(int(sym_expr.p), int(sym_expr.q)))
  if isinstance(sym_expr, sp.Float):
    return Const(float(sym_expr))
  if isinstance(sym_expr, sp.Symbol):
    return Var(str(sym_expr.name))
  if isinstance(sym_expr, sp.Add):
    args = [sympy_to_expr(a) for a in sym_expr.args]
    acc = args[0]
    for a in args[1:]:
      acc = Add(acc, a)
    return acc
  if isinstance(sym_expr, sp.Mul):
    args = [sympy_to_expr(a) for a in sym_expr.args]
    acc = args[0]
    for a in args[1:]:
      acc = Mul(acc, a)
    return acc
  if isinstance(sym_expr, sp.Pow):
    base, exp = sym_expr.args
    if exp.is_Integer:
      e_int = int(exp)
      if e_int == -1:
        return Div(Const(1), sympy_to_expr(base))
      if e_int < 0:
        return Div(Const(1), sympy_to_expr(base) ** (-e_int))
      return sympy_to_expr(base) ** e_int
  raise TypeError(f"Unsupported SymPy node in sympy_to_expr: {type(sym_expr)} ({sym_expr})")


def compile_rational_pfd(
    kernel_name: str,
    output_specs: Sequence[Tuple[str, Any, Sequence[Tuple[str, Any]], Sequence[int]]],
    vars_z: Sequence[Any],
    fuse_fma: bool = True,
) -> CompiledKernel:
  """Compile multivariate rational expressions via FOLD NBC partial fraction decomposition."""
  from fold_mb.nbc_pfd import fold_mb_nbc_reduce
  import sympy as sp

  expr_outputs: List[Tuple[str, Expr]] = []
  for out_name, num_expr, forms, init_m in output_specs:
    form_map = {name: sympy_to_expr(sp.expand(f_expr)) for name, f_expr in forms}
    nbc_terms, _, _, _ = fold_mb_nbc_reduce(
        num_expr, list(forms), list(vars_z), init_m=tuple(init_m)
    )
    acc: Optional[Expr] = None
    for key_tup, coeff in nbc_terms.items():
      if coeff == 0:
        continue
      names_tup, powers_tup = key_tup
      term_e = sympy_to_expr(coeff)
      for h_name, pw in zip(names_tup, powers_tup):
        if pw > 0:
          inv_h = Div(Const(1), form_map[h_name])
          for _ in range(pw):
            term_e = Mul(term_e, inv_h)
      acc = term_e if acc is None else Add(acc, term_e)
    if acc is None:
      acc = Const(0)
    expr_outputs.append((out_name, acc))

  input_names = sorted(str(v.name) for v in vars_z)
  return compile_expressions(kernel_name, expr_outputs, input_vars=input_names, fuse_fma=fuse_fma)



def compile_symbolic_matrix_inverse(
    kernel_name: str,
    mat_entries: Sequence[Sequence[Expr]],
    input_vars: Optional[List[str]] = None,
    fuse_fma: bool = True,
) -> CompiledKernel:
  """Compile an n x n symbolic matrix inverse via FOLD memoized sub-minor DAG.

  Shares all O(binom(n, k)^2) intermediate sub-minors across det(M) and all n^2
  adjugate entries, computing only ONE scalar division `inv_det = 1 / det` instead
  of n^2 divisions or O(n!) Leibniz blowup.
  """
  from .cse import _fuse_fma_node

  n = len(mat_entries)
  if n == 0 or any(len(row) != n for row in mat_entries):
    raise ValueError("mat_entries must be a non-empty square n x n matrix.")

  if input_vars is None:
    found = set()
    def _walk(e: Expr) -> None:
      if isinstance(e, Var):
        found.add(e.name)
      elif isinstance(e, Neg):
        _walk(e.inner)
      elif isinstance(e, (Add, Sub, Mul)):
        _walk(e.left); _walk(e.right)
      elif isinstance(e, Div):
        _walk(e.num); _walk(e.den)
      elif isinstance(e, FMA):
        _walk(e.a); _walk(e.b); _walk(e.c)
    for r in mat_entries:
      for cell in r:
        _walk(cell)
    input_vars = sorted(found)

  assignments: List[Tuple[str, Expr]] = []
  minor_vars: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Expr] = {}
  tmp_idx = 0

  def _new_tmp(rhs: Expr) -> Var:
    nonlocal tmp_idx
    v = Var(f"m{tmp_idx}")
    tmp_idx += 1
    rhs_opt = _fuse_fma_node(rhs) if fuse_fma else rhs
    assignments.append((v.name, rhs_opt))
    return v

  def _minor_dag(rows: Tuple[int, ...], cols: Tuple[int, ...]) -> Expr:
    key = (rows, cols)
    if key in minor_vars:
      return minor_vars[key]
    k = len(rows)
    if k == 0:
      return Const(1)
    if k == 1:
      return mat_entries[rows[0]][cols[0]]
    if k == 2:
      r0, r1 = rows
      c0, c1 = cols
      expr = Sub(
          Mul(mat_entries[r0][c0], mat_entries[r1][c1]),
          Mul(mat_entries[r0][c1], mat_entries[r1][c0]),
      )
      v = _new_tmp(expr)
      minor_vars[key] = v
      return v

    r0 = rows[0]
    rem_r = rows[1:]
    acc: Optional[Expr] = None
    for cp, c_idx in enumerate(cols):
      sub = _minor_dag(rem_r, cols[:cp] + cols[cp + 1:])
      term = Mul(mat_entries[r0][c_idx], sub)
      if acc is None:
        acc = term
      elif cp % 2 == 1:
        acc = Sub(acc, term)
      else:
        acc = Add(acc, term)
    assert acc is not None
    v = _new_tmp(acc)
    minor_vars[key] = v
    return v

  all_idx = tuple(range(n))
  det_expr = _minor_dag(all_idx, all_idx)
  inv_det_var = _new_tmp(Div(Const(1), det_expr))

  outputs: List[Tuple[str, Expr]] = []
  for i in range(n):
    for j in range(n):
      rem_r = tuple(r for r in range(n) if r != j)
      rem_c = tuple(c for c in range(n) if c != i)
      cof = _minor_dag(rem_r, rem_c)
      signed_cof = Neg(cof) if ((i + j) % 2 == 1) else cof
      out_expr = Mul(signed_cof, inv_det_var)
      outputs.append((f"inv_{i}_{j}", out_expr))

  return CompiledKernel(
      kernel_name=kernel_name,
      input_vars=input_vars,
      output_vars=[name for name, _ in outputs],
      assignments=assignments,
      outputs=outputs,
      raw_exprs=[e for _, e in outputs],
  )
