"""Computational AST and DAG representation for certified Silicon code generation."""

from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple, Union


class Expr:
  """Base class for all computational expression DAG nodes."""

  def eval(self, env: Dict[str, float]) -> float:
    raise NotImplementedError

  def to_canonical_key(self) -> Tuple[Any, ...]:
    raise NotImplementedError

  def __add__(self, other: Any) -> "Expr":
    return Add(self, _to_expr(other))

  def __radd__(self, other: Any) -> "Expr":
    return Add(_to_expr(other), self)

  def __sub__(self, other: Any) -> "Expr":
    return Sub(self, _to_expr(other))

  def __rsub__(self, other: Any) -> "Expr":
    return Sub(_to_expr(other), self)

  def __mul__(self, other: Any) -> "Expr":
    return Mul(self, _to_expr(other))

  def __rmul__(self, other: Any) -> "Expr":
    return Mul(_to_expr(other), self)

  def __truediv__(self, other: Any) -> "Expr":
    return Div(self, _to_expr(other))

  def __rtruediv__(self, other: Any) -> "Expr":
    return Div(_to_expr(other), self)

  def __neg__(self) -> "Expr":
    return Neg(self)

  def __pow__(self, power: int) -> "Expr":
    if not isinstance(power, int):
      raise TypeError(f"Power must be integer, got {type(power)}")
    if power == 0:
      return Const(1)
    if power == 1:
      return self
    if power > 1:
      res = self
      for _ in range(power - 1):
        res = Mul(res, self)
      return res
    raise ValueError("Negative powers not supported in polynomial AST.")


def _to_expr(val: Any) -> Expr:
  if isinstance(val, Expr):
    return val
  if isinstance(val, (int, float, Fraction)):
    return Const(val)
  raise TypeError(f"Cannot convert {type(val)} to Expr")


class Const(Expr):

  def __init__(self, val: Union[int, float, Fraction]):
    self.val = val

  def eval(self, env: Dict[str, float]) -> float:
    return float(self.val)

  def to_canonical_key(self) -> Tuple[Any, ...]:
    return ("CONST", float(self.val))

  def __repr__(self) -> str:
    return str(self.val)


class Var(Expr):

  def __init__(self, name: str):
    self.name = name

  def eval(self, env: Dict[str, float]) -> float:
    if self.name not in env:
      raise KeyError(f"Variable '{self.name}' not found in environment.")
    return env[self.name]

  def to_canonical_key(self) -> Tuple[Any, ...]:
    return ("VAR", self.name)

  def __repr__(self) -> str:
    return self.name


class Add(Expr):

  def __init__(self, left: Expr, right: Expr):
    self.left = left
    self.right = right

  def eval(self, env: Dict[str, float]) -> float:
    return self.left.eval(env) + self.right.eval(env)

  def to_canonical_key(self) -> Tuple[Any, ...]:
    k1, k2 = self.left.to_canonical_key(), self.right.to_canonical_key()
    return ("ADD", tuple(sorted([k1, k2], key=str)))

  def __repr__(self) -> str:
    return f"({self.left} + {self.right})"


class Sub(Expr):

  def __init__(self, left: Expr, right: Expr):
    self.left = left
    self.right = right

  def eval(self, env: Dict[str, float]) -> float:
    return self.left.eval(env) - self.right.eval(env)

  def to_canonical_key(self) -> Tuple[Any, ...]:
    return ("SUB", self.left.to_canonical_key(), self.right.to_canonical_key())

  def __repr__(self) -> str:
    return f"({self.left} - {self.right})"


class Mul(Expr):

  def __init__(self, left: Expr, right: Expr):
    self.left = left
    self.right = right

  def eval(self, env: Dict[str, float]) -> float:
    return self.left.eval(env) * self.right.eval(env)

  def to_canonical_key(self) -> Tuple[Any, ...]:
    k1, k2 = self.left.to_canonical_key(), self.right.to_canonical_key()
    return ("MUL", tuple(sorted([k1, k2], key=str)))

  def __repr__(self) -> str:
    return f"({self.left} * {self.right})"


class Div(Expr):

  def __init__(self, num: Expr, den: Expr):
    self.num = num
    self.den = den

  def eval(self, env: Dict[str, float]) -> float:
    d = self.den.eval(env)
    if d == 0.0:
      raise ZeroDivisionError(f"Division by zero in expression: {self}")
    return self.num.eval(env) / d

  def to_canonical_key(self) -> Tuple[Any, ...]:
    return ("DIV", self.num.to_canonical_key(), self.den.to_canonical_key())

  def __repr__(self) -> str:
    return f"({self.num} / {self.den})"


class Neg(Expr):

  def __init__(self, inner: Expr):
    self.inner = inner

  def eval(self, env: Dict[str, float]) -> float:
    return -self.inner.eval(env)

  def to_canonical_key(self) -> Tuple[Any, ...]:
    return ("NEG", self.inner.to_canonical_key())

  def __repr__(self) -> str:
    return f"(-{self.inner})"


class FMA(Expr):
  """Fused Multiply-Add: (a * b) + c evaluated in 1 CPU/GPU instruction."""

  def __init__(self, a: Expr, b: Expr, c: Expr):
    self.a = a
    self.b = b
    self.c = c

  def eval(self, env: Dict[str, float]) -> float:
    return self.a.eval(env) * self.b.eval(env) + self.c.eval(env)

  def to_canonical_key(self) -> Tuple[Any, ...]:
    k_a, k_b = self.a.to_canonical_key(), self.b.to_canonical_key()
    k_mul = tuple(sorted([k_a, k_b], key=str))
    return ("FMA", k_mul, self.c.to_canonical_key())

  def __repr__(self) -> str:
    return f"std::fma({self.a}, {self.b}, {self.c})"


def count_flops(expr: Expr) -> Dict[str, int]:
  """Recursively count the number of floating-point operations in an expression."""
  stats = {"add_sub": 0, "mul": 0, "fma": 0, "div": 0, "total": 0}

  def _walk(e: Expr) -> None:
    if isinstance(e, (Const, Var)):
      return
    if isinstance(e, Neg):
      stats["add_sub"] += 1
      stats["total"] += 1
      _walk(e.inner)
    elif isinstance(e, (Add, Sub)):
      stats["add_sub"] += 1
      stats["total"] += 1
      _walk(e.left)
      _walk(e.right)
    elif isinstance(e, Mul):
      stats["mul"] += 1
      stats["total"] += 1
      _walk(e.left)
      _walk(e.right)
    elif isinstance(e, Div):
      stats["div"] += 1
      stats["total"] += 1
      _walk(e.num)
      _walk(e.den)
    elif isinstance(e, FMA):
      stats["fma"] += 1
      stats["total"] += 1
      _walk(e.a)
      _walk(e.b)
      _walk(e.c)

  _walk(expr)
  return stats
