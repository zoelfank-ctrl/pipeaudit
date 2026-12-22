"""LeakBench -- the executable ground-truth benchmark for PipeAudit.

The package ships the generator for the controlled synthetic stratum (S) and
the runner that scores a PipeAudit build against it:

    python -m benchmark.leakbench generate --out benchmark/cases
    python -m benchmark.leakbench run --cases benchmark/cases --seeds 0-2 --workers 4

See ``benchmark/README.md`` for the stratum design and the ground-truth schema.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
