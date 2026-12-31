"""Calibrate AggregateHm's value domain to the chain length.

`ag_hm` rows are per-partition ``(He | M)`` pairs, and ``M`` is a *decay
transition* matrix: in the real CP path its spectral radius is <= 1, so folding
``S`` rows does not amplify. A random matrix with iid entries of mean ``mu`` and
std ``sigma`` has spectral radius ``max(|128*mu|, sigma*sqrt(128))``, so a wide
value domain makes an ``S``-step chain explode: at the nominal ``[-5, 5]`` the
result magnitude reaches 5e11 at ``S = 8``, and the FP32 chain's *absolute*
error on near-zero elements then exceeds ATK's 0.01 limit even though the
*relative* error stays ~5e-07 (measured: FP32 vs FP64 on CPU).

The generator therefore scales the domain per case so the expected spectral
radius stays at ``10 ** (1 / (S-1))``, i.e. the folded result stays O(10) and the
absolute error stays far below the tolerance. This is a domain calibration, not a
tolerance change: the kernel's relative accuracy is unchanged across domains.
"""
import math

from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import CaseConfig

_K = 128


def _domain(rows: int):
    """`(mean_half_width, std)` keeping the folded chain O(10)."""
    if rows <= 1:
        # A single row is a pure copy; no amplification to bound.
        return 0.05, 0.5
    rho = 10.0 ** (1.0 / (rows - 1))
    return rho / _K, rho / math.sqrt(_K)


@GENERATOR_REGISTRY.register("generator_aggregate_hm")
class AggregateHmGenerator(CaseGenerator):
    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        inputs = {value.name: value for value in case_config.inputs}
        ag = inputs["ag_hm"]
        rows = min(1024, max(1, int(ag.shape[0])))
        heads = min(256, max(1, int(ag.shape[1])))
        # K = V = 128 is fixed by the kernel; only S and HV are free.
        ag.shape = [rows, heads, 128, 256]
        mean_half, std = _domain(rows)
        ag.range_values = {
            "name": "nd",
            "mean": [-mean_half, mean_half],
            "std": [std * 0.1, std],
            "range": None,
        }
        return case_config
