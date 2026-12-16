"""Horner's Rule and FMA factorization for optimal polynomial evaluation."""

from typing import Dict, List, Sequence
from .ast import Const, Expr, FMA, Var


def polynomial_to_horner_fma(coeffs: Sequence[float], var_name: str) -> Expr:
  """Convert a polynomial sum_{i=0}^{d} coeffs[i] * x^i into optimal Horner FMA form.

  coeffs is ordered ascending: coeffs[0] is constant, coeffs[-1] is leading degree.
  Uses hardware FMA chaining: acc = fma(acc, x, coeffs[i]).
  """
  if not coeffs:
    return Const(0)
  d = len(coeffs) - 1
  x = Var(var_name)
  acc: Expr = Const(coeffs[d])

  for i in range(d - 1, -1, -1):
    c = Const(coeffs[i])
    acc = FMA(acc, x, c)

  return acc
