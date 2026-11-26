"""Benchmark & reporting subsystem (see docs/BENCHMARK.md). Kept separate from inference code:
model access goes only through adapters.ModelAdapter."""
from .runner import BenchmarkRunner
from .schema import BenchmarkConfig, InputSpec, ModelSpec
from .session import load_session

__all__ = ["BenchmarkRunner", "BenchmarkConfig", "InputSpec", "ModelSpec", "load_session"]
