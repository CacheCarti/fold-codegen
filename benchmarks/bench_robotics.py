"""Benchmark FOLD-Silicon against complex 6-DOF robotics and MIMO control kernels."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fold_codegen.ast import Const, Var
from fold_codegen.compiler import compile_expressions
from fold_codegen.emitter_cpp import emit_cpp_header
from fold_codegen.emitter_cuda import emit_cuda_header


def run_robotics_benchmark():
  print("=" * 75)
  print("FOLD-Silicon: 6-DOF Robotic Dynamics & Control Compilation Benchmark")
  print("=" * 75)

  # 6-DOF Manipulator joint variables and link lengths
  q = [Var(f"q{i}") for i in range(1, 7)]
  l = [Var(f"l{i}") for i in range(1, 7)]

  # End-effector position and orientation Jacobian entries (symbolic trig-polynomials)
  x_pos = l[0] * q[0] + l[1] * (q[0] * q[1] - q[2]) + l[2] * (q[0] * q[1] * q[2] - q[3])
  y_pos = l[0] * q[1] + l[1] * (q[1] * q[2] + q[0]) + l[2] * (q[1] * q[2] * q[3] + q[4])
  z_pos = l[3] * q[2] + l[4] * (q[3] * q[4] - q[5]) + l[5] * (q[0] * q[1] * q[2] * q[3])

  # Velocity Jacobian components
  jx_1 = l[1] * q[1] + l[2] * (q[1] * q[2])
  jx_2 = l[1] * q[0] + l[2] * (q[0] * q[2])
  jx_3 = l[2] * (q[0] * q[1])

  specs = [
      ("x_ee", x_pos),
      ("y_ee", y_pos),
      ("z_ee", z_pos),
      ("jx_1", jx_1),
      ("jx_2", jx_2),
      ("jx_3", jx_3),
  ]

  t0 = time.perf_counter()
  kernel = compile_expressions("puma_6dof_jacobian", specs)
  compile_time_ms = (time.perf_counter() - t0) * 1000
  stats = kernel.stats()

  print(f"Compilation Time:              {compile_time_ms:.2f} ms")
  print(f"Raw Input FLOPs:               {stats['raw_flops']}")
  print(f"Silicon Compiled FLOPs:        {stats['optimized_flops']}")
  print(f"Hardware FMAs Fused:           {stats['fma_count']}")
  print(f"Common Subexpressions (CSE):   {stats['n_intermediates']}")
  print(f"FLOP Reduction Ratio:          {stats['flop_reduction_ratio']}x")

  cpp_code = emit_cpp_header(kernel)
  cuda_code = emit_cuda_header(kernel)
  print(f"Generated C++20 Header:        {len(cpp_code.splitlines())} lines")
  print(f"Generated CUDA Kernel:         {len(cuda_code.splitlines())} lines")
  print("=" * 75)


if __name__ == "__main__":
  run_robotics_benchmark()
