"""Greedy Common Subexpression Elimination (CSE) & FMA Fusion for Computational DAGs."""

from collections import Counter
from typing import Dict, List, Set, Tuple

from .ast import Add, Const, Div, Expr, FMA, Mul, Neg, Sub, Var


class CSEOptimizer:
  """Eliminates redundant subexpressions and fuses FMA operations."""

  def __init__(self, prefix: str = "t"):
    self.prefix = prefix
    self.temp_counter = 0

  def _new_temp(self) -> Var:
    v = Var(f"{self.prefix}{self.temp_counter}")
    self.temp_counter += 1
    return v

  def optimize(
      self,
      exprs: List[Expr],
      min_occurrences: int = 2,
      fuse_fma: bool = True,
  ) -> Tuple[List[Tuple[str, Expr]], List[Expr]]:
    """Perform multi-target greedy CSE on a list of expressions.

    Returns:
        (assignments: List[(var_name, expr)], simplified_exprs: List[Expr])
    """
    assignments: List[Tuple[str, Expr]] = []

    # Step 1: Count subexpression frequencies
    counts: Counter = Counter()

    def _count(e: Expr) -> None:
      if isinstance(e, (Const, Var)):
        return
      counts[e.to_canonical_key()] += 1
      if isinstance(e, Neg):
        _count(e.inner)
      elif isinstance(e, (Add, Sub, Mul)):
        _count(e.left)
        _count(e.right)
      elif isinstance(e, Div):
        _count(e.num)
        _count(e.den)
      elif isinstance(e, FMA):
        _count(e.a)
        _count(e.b)
        _count(e.c)

    for ex in exprs:
      _count(ex)

    # Step 2: Extract candidates that appear >= min_occurrences
    candidate_keys: Set[Tuple] = {k for k, v in counts.items() if v >= min_occurrences}
    key_to_var: Dict[Tuple, Var] = {}

    def _replace(e: Expr) -> Expr:
      if isinstance(e, (Const, Var)):
        return e

      key = e.to_canonical_key()
      if key in key_to_var:
        return key_to_var[key]

      # Recursively replace children
      if isinstance(e, Neg):
        new_e = Neg(_replace(e.inner))
      elif isinstance(e, Add):
        new_e = Add(_replace(e.left), _replace(e.right))
      elif isinstance(e, Sub):
        new_e = Sub(_replace(e.left), _replace(e.right))
      elif isinstance(e, Mul):
        new_e = Mul(_replace(e.left), _replace(e.right))
      elif isinstance(e, Div):
        new_e = Div(_replace(e.num), _replace(e.den))
      elif isinstance(e, FMA):
        new_e = FMA(_replace(e.a), _replace(e.b), _replace(e.c))
      else:
        new_e = e

      if key in candidate_keys:
        tmp_var = self._new_temp()
        assignments.append((tmp_var.name, new_e))
        key_to_var[key] = tmp_var
        return tmp_var

      return new_e

    simplified = [_replace(ex) for ex in exprs]

    # Step 3: FMA Fusion: (a * b) + c -> FMA(a, b, c)
    if fuse_fma:
      fused_assignments = []
      for vname, rhs in assignments:
        fused_assignments.append((vname, _fuse_fma_node(rhs)))
      assignments = fused_assignments
      simplified = [_fuse_fma_node(ex) for ex in simplified]

    return assignments, simplified


def _fuse_fma_node(e: Expr) -> Expr:
  """Detect and fuse (a * b) + c and c + (a * b) into FMA(a, b, c)."""
  if isinstance(e, (Const, Var)):
    return e
  if isinstance(e, Neg):
    return Neg(_fuse_fma_node(e.inner))
  if isinstance(e, Div):
    return Div(_fuse_fma_node(e.num), _fuse_fma_node(e.den))

  if isinstance(e, Add):
    l_fused = _fuse_fma_node(e.left)
    r_fused = _fuse_fma_node(e.right)
    if isinstance(l_fused, Mul):
      return FMA(l_fused.left, l_fused.right, r_fused)
    if isinstance(r_fused, Mul):
      return FMA(r_fused.left, r_fused.right, l_fused)
    return Add(l_fused, r_fused)

  if isinstance(e, Sub):
    l_fused = _fuse_fma_node(e.left)
    r_fused = _fuse_fma_node(e.right)
    if isinstance(l_fused, Mul):
      return FMA(l_fused.left, l_fused.right, Neg(r_fused))
    return Sub(l_fused, r_fused)

  if isinstance(e, Mul):
    return Mul(_fuse_fma_node(e.left), _fuse_fma_node(e.right))

  if isinstance(e, FMA):
    return FMA(_fuse_fma_node(e.a), _fuse_fma_node(e.b), _fuse_fma_node(e.c))

  return e
