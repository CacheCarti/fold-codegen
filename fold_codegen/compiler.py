"""FOLD Certified Symbolic-to-Silicon Compiler Pipeline."""

from fractions import Fraction
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .ast import Add, Const, Div, Expr, FMA, Mul, Neg, Sub, Var, count_flops
from .cse import CSEOptimizer


class CompiledKernel:
  """A compiled, branch-free computational kernel ready for C++20/CUDA codegen."""

  def __init__(
      self,
      kernel_name: str,
      input_vars: List[str],
      output_vars: List[str],
      assignments: List[Tuple[str, Expr]],
      outputs: List[Tuple[str, Expr]],
      raw_exprs: List[Expr],
  ):
    self.kernel_name = kernel_name
    self.input_vars = input_vars
    self.output_vars = output_vars
    self.assignments = assignments
    self.outputs = outputs
    self.raw_exprs = raw_exprs

  def stats(self) -> Dict[str, Any]:
    raw_total = sum(count_flops(e)["total"] for e in self.raw_exprs)
    raw_divs = sum(count_flops(e)["div"] for e in self.raw_exprs)

    opt_total = sum(count_flops(rhs)["total"] for _, rhs in self.assignments) + sum(
        count_flops(rhs)["total"] for _, rhs in self.outputs
    )
    opt_fmas = sum(count_flops(rhs)["fma"] for _, rhs in self.assignments) + sum(
        count_flops(rhs)["fma"] for _, rhs in self.outputs
    )
    opt_divs = sum(count_flops(rhs)["div"] for _, rhs in self.assignments) + sum(
        count_flops(rhs)["div"] for _, rhs in self.outputs
    )

    return {
        "raw_flops": raw_total,
        "raw_divisions": raw_divs,
        "optimized_flops": opt_total,
        "fma_count": opt_fmas,
        "optimized_divisions": opt_divs,
        "n_intermediates": len(self.assignments),
        "flop_reduction_ratio": round(raw_total / max(1, opt_total), 2),
    }

  def eval(self, env: Dict[str, float]) -> Dict[str, float]:
    """Execute the compiled kernel on concrete floating-point inputs."""
    local_env = dict(env)
    for vname, rhs in self.assignments:
      local_env[vname] = rhs.eval(local_env)
    res = {}
    for out_name, rhs in self.outputs:
      res[out_name] = rhs.eval(local_env)
    return res


def compile_expressions(
    kernel_name: str,
    output_specs: List[Tuple[str, Expr]],
    input_vars: Optional[List[str]] = None,
    fuse_fma: bool = True,
) -> CompiledKernel:
  """Compile a list of (output_name, Expr) pairs into an optimized Silicon DAG kernel."""
  out_names = [name for name, _ in output_specs]
  raw_exprs = [expr for _, expr in output_specs]

  if input_vars is None:
    found_vars = set()

    def _get_vars(e: Expr) -> None:
      if isinstance(e, Var):
        found_vars.add(e.name)
      elif isinstance(e, Neg):
        _get_vars(e.inner)
      elif isinstance(e, (Add, Sub, Mul)):
        _get_vars(e.left)
        _get_vars(e.right)
      elif isinstance(e, Div):
        _get_vars(e.num)
        _get_vars(e.den)
      elif isinstance(e, FMA):
        _get_vars(e.a)
        _get_vars(e.b)
        _get_vars(e.c)

    for ex in raw_exprs:
      _get_vars(ex)
    input_vars = sorted(found_vars)

  opt = CSEOptimizer(prefix="t")
  assignments, simplified_exprs = opt.optimize(raw_exprs, min_occurrences=2, fuse_fma=fuse_fma)
  optimized_outputs = list(zip(out_names, simplified_exprs))

  return CompiledKernel(
      kernel_name=kernel_name,
      input_vars=input_vars,
      output_vars=out_names,
      assignments=assignments,
      outputs=optimized_outputs,
      raw_exprs=raw_exprs,
  )
