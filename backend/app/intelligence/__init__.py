"""PSYNERGY AI Intelligence Package.

Owned by Vedant (feat/vedant-intelligence).
Exports the Behavioural Analysis Agent, Personalisation Agent,
Adaptive Scheduling utilities, and Dashboard/Report Analytics.
"""

from .analytics import generate_dashboard_summary, generate_report
from .behavioural import run as run_behavioural_analysis
from .personalisation import run as run_personalisation
from .scheduler import (
    calculate_next_checkin,
    is_within_quiet_hours,
    suggest_next_checkin,
)

__all__ = [
    "run_behavioural_analysis",
    "run_personalisation",
    "is_within_quiet_hours",
    "calculate_next_checkin",
    "suggest_next_checkin",
    "generate_dashboard_summary",
    "generate_report",
]
