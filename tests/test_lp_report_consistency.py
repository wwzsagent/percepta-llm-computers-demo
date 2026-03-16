from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

from check_lp_report_consistency import verify_report_refs
from run_lp_pre6am_report import build_report_and_summary


def test_pre6am_report_generation_and_consistency_check():
    md_path, summary_path, _ = build_report_and_summary()
    assert md_path.exists()
    assert summary_path.exists()

    result = verify_report_refs(md_path=md_path, summary_path=summary_path)
    assert result["ok"] is True
    assert result["missing"] == []
    assert result["n_checked"] >= 6
