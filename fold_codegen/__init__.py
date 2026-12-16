"""FOLD-Silicon (fold-codegen): Certified Symbolic-to-Silicon Compiler.

Powered by FOLD (Finite Orbit-Lattice Decomposition).
"""

from .ast import Add, Const, Div, Expr, FMA, Mul, Neg, Sub, Var, count_flops
from .cert_lean import emit_lean4_certificate
from .compiler import CompiledKernel, compile_expressions
from .cse import CSEOptimizer
from .emitter_cpp import emit_cpp_header
from .emitter_cuda import emit_cuda_header
from .fold_bridge import compile_rational_pfd, compile_symbolic_matrix_inverse, sympy_to_expr
from .horner import polynomial_to_horner_fma

__version__ = "0.2.0"
__all__ = [
    "Expr",
    "Const",
    "Var",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Neg",
    "FMA",
    "count_flops",
    "CSEOptimizer",
    "polynomial_to_horner_fma",
    "CompiledKernel",
    "compile_expressions",
    "compile_rational_pfd",
    "compile_symbolic_matrix_inverse",
    "sympy_to_expr",
    "emit_cpp_header",
    "emit_cuda_header",
    "emit_lean4_certificate",
]
