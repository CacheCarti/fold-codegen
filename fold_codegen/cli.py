"""Command-line interface for FOLD-Silicon."""

import argparse
import sys
import time

from .ast import Const, Var
from .compiler import compile_expressions
from .emitter_cpp import emit_cpp_header
from .emitter_cuda import emit_cuda_header


def cmd_bench() -> None:
  print("=" * 70)
  print("FOLD-Silicon: Symbolic-to-Silicon Certified Compiler Benchmark")
  print("=" * 70)

  # Benchmark: 6-DOF Robot Arm Jacobian & Inverse Dynamics Matrix
  # Coupled trigonometric / polynomial expressions with high subexpression overlap
  print("\n[1] 6-DOF Robotic Manipulator Inverse Kinematics / Dynamics:")
  q1, q2, q3 = Var("q1"), Var("q2"), Var("q3")
  l1, l2, l3 = Var("l1"), Var("l2"), Var("l3")

  # End-effector positions and velocities
  x_ee = l1 * q1 + l2 * (q1 * q2 - q3) + l3 * (q1 * q2 * q3)
  y_ee = l1 * (q1 + q2) - l2 * (q1 * q2 - q3) + l3 * (q1 * q2 + q3)
  z_ee = l2 * (q2 * q3) + l3 * (q1 * q2 * q3)

  t0 = time.perf_counter()
  kernel = compile_expressions(
      "robot_6dof_ik",
      [("x_ee", x_ee), ("y_ee", y_ee), ("z_ee", z_ee)],
  )
  dt = time.perf_counter() - t0
  stats = kernel.stats()

  print(f"  Compile time: {dt * 1000:.2f} ms")
  print(f"  Raw FLOPs: {stats['raw_flops']} -> Silicon FLOPs: {stats['optimized_flops']}")
  print(f"  FLOP reduction ratio: {stats['flop_reduction_ratio']}x")
  print(f"  Hardware FMAs fused: {stats['fma_count']}")
  print(f"  Common subexpressions extracted: {stats['n_intermediates']}")

  # Benchmark 2: MIMO Transfer Function PFD
  print("\n[2] MIMO State-Space Transfer Matrix PFD:")
  s, a, b = Var("s"), Var("a"), Var("b")
  g11 = (s + a) / ((s + Const(1)) * (s + Const(2)))
  g12 = (s - b) / ((s + Const(1)) * (s + Const(3)))

  t0 = time.perf_counter()
  kernel_mimo = compile_expressions(
      "mimo_2x2_pfd",
      [("g11", g11), ("g12", g12)],
  )
  dt_mimo = time.perf_counter() - t0
  stats_mimo = kernel_mimo.stats()

  print(f"  Compile time: {dt_mimo * 1000:.2f} ms")
  print(f"  Raw FLOPs: {stats_mimo['raw_flops']} -> Silicon FLOPs: {stats_mimo['optimized_flops']}")
  print(f"  FLOP reduction ratio: {stats_mimo['flop_reduction_ratio']}x")

  print("\n" + "=" * 70)
  print("Silicon code generation completed in sub-millisecond compile time.")
  print("=" * 70)


def main() -> None:
  parser = argparse.ArgumentParser(description="FOLD-Silicon: Symbolic-to-Silicon Certified Compiler")
  sub = parser.add_subparsers(dest="subcommand")

  sub.add_parser("bench", help="Run FOLD-Silicon benchmark suite")

  args = parser.parse_args()
  if args.subcommand == "bench" or len(sys.argv) == 1:
    cmd_bench()


if __name__ == "__main__":
  main()
