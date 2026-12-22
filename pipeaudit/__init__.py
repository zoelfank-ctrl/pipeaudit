"""PipeAudit -- localise, quantify and repair data leakage in ML pipelines.

Public API
----------
scan_script(path)                 static scan; returns ScanResult
run_script(path, seed=..., ...)   instrumented execution; returns RunResult
quantify_script(path, ...)        counterfactual magnitude and attribution report
repair_script(path, ...)          minimal executable repair plus verification
"""

__version__ = "0.1.0"

from .semantics import FAMILY_LABELS, REGISTRY, SEVERITY, register_operator

__all__ = [
    "__version__",
    "REGISTRY",
    "FAMILY_LABELS",
    "SEVERITY",
    "register_operator",
]
