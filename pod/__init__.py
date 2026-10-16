"""Pay-only-for-Doubt: certified selective RAG with an option-value verification cascade."""

from pod.api import Certificate, PoD
from pod.certify import fixed_sequence_certify, hb_pvalue, joint_pvalues, risk_pvalues
from pod.policies import menu_policy, pod_policy

__all__ = [
    "PoD",
    "Certificate",
    "fixed_sequence_certify",
    "risk_pvalues",
    "hb_pvalue",
    "joint_pvalues",
    "menu_policy",
    "pod_policy",
]
__version__ = "1.0.0"
