"""evalcheck: reads the files an LLM evaluation run writes and fails the job when a score does not cover what it says it covers."""
__version__ = "0.7.0"

from evalcheck.compare import compare_rollouts, compare_rollouts_files
from evalcheck.html_report import render_html_report, write_html_report
from evalcheck.omissions import audit_path
from evalcheck.rollout import audit_rollouts, audit_rollouts_file
from evalcheck.stability import analyze_stability
from evalcheck.ties import audit_paired_tsv, audit_scored_tsv

__all__ = [
    "__version__",
    "audit_path",
    "audit_rollouts",
    "audit_rollouts_file",
    "compare_rollouts",
    "compare_rollouts_files",
    "analyze_stability",
    "audit_scored_tsv",
    "audit_paired_tsv",
    "render_html_report",
    "write_html_report",
]
