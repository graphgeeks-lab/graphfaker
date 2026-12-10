"""Evaluation across synthetic and public labelled graphs.

:mod:`.tasks` puts GraphFaker banks, IBM's AMLworld and the Elliptic dataset into one
node-classification shape; :mod:`.agreement` tests whether the synthetic worlds order
detection methods the way the public data does. ``examples/rank_agreement_study.py`` runs it.
"""

from graphfaker.evaluation.agreement import compare, kendall_tau, pairwise, per_arm, seal, verify_seal
from graphfaker.evaluation.tasks import (
    NodeTask,
    from_fraud_run,
    hardness_profile,
    neighbourhood_features,
    read_elliptic,
    read_ibm_aml,
)

__all__ = [
    "NodeTask",
    "compare",
    "from_fraud_run",
    "hardness_profile",
    "kendall_tau",
    "neighbourhood_features",
    "pairwise",
    "per_arm",
    "read_elliptic",
    "read_ibm_aml",
    "seal",
    "verify_seal",
]
