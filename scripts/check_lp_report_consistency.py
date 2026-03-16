from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_MD = ROOT / "reports" / "2026-03-14_0600_lp_research_report.md"
SUMMARY_JSON = ROOT / "reports" / "2026-03-14_0600_lp_research_report.summary.json"

PATH_TICK_RE = re.compile(r"`(/Users/openclaw/[^`]+)`")


def collect_paths_from_md(md_path: Path) -> list[str]:
    text = md_path.read_text(encoding="utf-8")
    return sorted(set(PATH_TICK_RE.findall(text)))


def verify_report_refs(md_path: Path = REPORT_MD, summary_path: Path = SUMMARY_JSON) -> dict:
    if not md_path.exists():
        return {"ok": False, "missing": [str(md_path)], "checked": []}
    if not summary_path.exists():
        return {"ok": False, "missing": [str(summary_path)], "checked": [str(md_path)]}

    ref_paths = collect_paths_from_md(md_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_paths = summary.get("artifact_paths", [])

    checked = sorted(set(ref_paths + summary_paths + [str(md_path), str(summary_path)]))
    missing = [p for p in checked if not Path(p).exists()]

    return {
        "ok": len(missing) == 0,
        "checked": checked,
        "missing": missing,
        "n_checked": len(checked),
    }


if __name__ == "__main__":
    out = verify_report_refs()
    if out["ok"]:
        print("LP report consistency check passed")
        print(f"checked={out['n_checked']}")
    else:
        print("LP report consistency check failed")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        raise SystemExit(1)
