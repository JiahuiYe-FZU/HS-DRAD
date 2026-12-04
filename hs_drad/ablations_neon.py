"""Single-Factor Mechanism Ablation Suite for Frozen HS-DRAD (`CandidateNeonAdaptor`).

Defines 9 static mechanism ablations + 3 streaming mechanism ablations as zero-arg subclasses
for controlled paired attribution via `experiments/run_benchmark.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

from hs_drad.candidate_neon import CandidateNeonAdaptor, HSDRADNeonConfig
from hs_drad.streaming_neon import StreamingNeonConfig


class AblNoOrientAdaptor(CandidateNeonAdaptor):
    """Ablation 1: Remove dual-channel detector-orientation prior (mu1 = 0 everywhere)."""

    name: str = "abl_no_orient"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(
            cfg=HSDRADNeonConfig(
                mu1_by_scale=(0.0, 0.0, 0.0, 0.0, 0.0),
                mu1_query=0.0,
            )
        )


class AblLegendreBasisAdaptor(CandidateNeonAdaptor):
    """Ablation 2: Replace Neumann Cosine KL basis with Shifted-Legendre polynomial basis."""

    name: str = "abl_legendre_basis"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(basis_type="legendre"))


class AblNoNullScaleAdaptor(CandidateNeonAdaptor):
    """Ablation 3: Drop nested tau=0 flat null hypothesis from the spectral mixture."""

    name: str = "abl_no_null_scale"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(
            cfg=HSDRADNeonConfig(
                taus=(0.6, 1.3, 2.5, 4.5),
                pis=(0.2836, 0.3134, 0.2388, 0.1642),
                mu1_by_scale=(0.45, 0.65, 0.0, 0.0),
            )
        )


class AblNoBootstrapAdaptor(CandidateNeonAdaptor):
    """Ablation 4: Disable Rubin Bayesian Bootstrap on rank-bin weights for tiny pools."""

    name: str = "abl_no_bootstrap"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(dirichlet_max_pool=0))


class AblRiskNeutralAdaptor(CandidateNeonAdaptor):
    """Ablation 5: Disable downside-risk aversion (lambda_down = 0.0, risk-neutral expectation)."""

    name: str = "abl_risk_neutral"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(lambda_down=0.0))


class AblStratifiedQueryAdaptor(CandidateNeonAdaptor):
    """Ablation 6: Replace M-DUQ active querying with pure balanced tail-aware stratification."""

    name: str = "abl_stratified_query"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(query_mode="stratified"))


class AblSMWVoIQueryAdaptor(CandidateNeonAdaptor):
    """Ablation 7: Replace M-DUQ with Rank-1 SMW Analytic-VoI lookahead (accuracy/speed check)."""

    name: str = "abl_smw_voi_query"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(query_mode="smw_voi"))


class AblNoCCNQTAdaptor(CandidateNeonAdaptor):
    """Ablation 8: Disable Contamination-Certified Normal Quantile Transport (k_pos = 0 fallback)."""

    name: str = "abl_no_ccnqt"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(use_ccnqt=False))


class AblNoOpGuardAdaptor(CandidateNeonAdaptor):
    """Ablation 9: Disable prevalence-mismatch operational guard (gamma_op = 0.0)."""

    name: str = "abl_no_op_guard"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(gamma_op=0.0))


class AblStreamOrientedAdaptor(CandidateNeonAdaptor):
    """Stream Ablation 10: Keep mu1 > 0 orientation prior active inside causal streaming."""

    name: str = "abl_stream_oriented"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(cfg=HSDRADNeonConfig(stream_zero_mean=False))


class AblStreamNoNullGateAdaptor(CandidateNeonAdaptor):
    """Stream Ablation 11: Disable nested-null stream gate & relax wakeup e-threshold."""

    name: str = "abl_stream_no_null_gate"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(
            stream_cfg=StreamingNeonConfig(
                wakeup_log_e_thresh=3.0,
                w_null_gate_stream=1.0,
                low_rho_thresh_stream=0.22,
                low_rho_op_slack_stream=0.0,
                low_rho_op_prob_min_stream=0.65,
                low_rho_op_prob_tol_stream=0.002,
                op_floor_stream=0.0,
                lambda_down_stream=1.25,
                gamma_op_stream=1.60,
                op_margin_stream=0.002,
                min_util_stream=0.006,
                gap_weight_stream=0.65,
            )
        )


class AblStreamNoOpGuardAdaptor(CandidateNeonAdaptor):
    """Stream Ablation 12: Disable streaming operational Pareto floor and op-prob guard."""

    name: str = "abl_stream_no_op_guard"
    version: str = "10B-HS-DRAD-abl"

    def __init__(self) -> None:
        super().__init__(
            stream_cfg=StreamingNeonConfig(
                wakeup_log_e_thresh=6.0,
                w_null_gate_stream=0.30,
                low_rho_thresh_stream=0.22,
                low_rho_op_slack_stream=0.0,
                low_rho_op_prob_min_stream=0.0,
                low_rho_op_prob_tol_stream=0.002,
                op_floor_stream=None,
                lambda_down_stream=1.25,
                gamma_op_stream=0.0,
                op_margin_stream=0.002,
                min_util_stream=0.006,
                gap_weight_stream=0.65,
            )
        )
