"""Look up one fault and severity level in the knowledge base.

Usage:
    python analysis/query_knowledge_base.py                       # list the faults
    python analysis/query_knowledge_base.py drift 2               # C-MAPSS turbofan engines
    python analysis/query_knowledge_base.py drift 2 --asset lithium_ion_cells

The same function can be imported by a data-quality monitor:

    from query_knowledge_base import lookup
    entry = lookup("missing_mnar", 1)
    if not entry["decision_safe"]:
        ...  # act on entry["recommended_response"]
"""

import json
import sys
from pathlib import Path

KB_PATH = Path(__file__).resolve().parents[1] / "knowledge_base" / "dq_twin_bench_knowledge_base.json"


def load(path=KB_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lookup(fault_id, level, asset="cmapss_turbofan", tolerance="0.05", kb=None):
    """Return the measured consequences of one fault at one severity level (1 to 5)."""
    kb = kb or load()
    if level not in kb["definitions"]["severity_levels"]:
        raise ValueError("level must be one of %s" % kb["definitions"]["severity_levels"])
    fault = next((f for f in kb["faults"] if f["id"] == fault_id), None)
    if fault is None:
        raise KeyError("unknown fault %r; known faults: %s" % (fault_id, ", ".join(f["id"] for f in kb["faults"])))
    c = fault["consequences"][asset]
    i = level - 1
    limit = c["decision_safe_limit"]["tolerance_" + tolerance]
    return {
        "fault": fault["name"],
        "asset": asset,
        "level": level,
        "severity_parameter": fault["severity_parameter"],
        "severity_value": fault["severity_values"][i],
        "risk_class": c["risk_class"],
        "decision_safe_limit": limit,
        "decision_safe": level <= limit,
        "interval_coverage": c["interval_coverage"][i],
        "false_alarm_rate": c["false_alarm_rate"][i],
        "missed_alarm_rate": c["missed_alarm_rate"][i],
        "maintenance_cost_ratio": c["maintenance_cost_ratio"][i],
        "corruption_robustness_index": c["corruption_robustness_index"][i],
        "recommended_response": fault["recommended_response"],
    }


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    asset = sys.argv[sys.argv.index("--asset") + 1] if "--asset" in sys.argv else "cmapss_turbofan"
    kb = load()
    if len(args) < 2:
        print("fault id                 class  limit  name")
        for f in kb["faults"]:
            c = f["consequences"][asset]
            print(f"{f['id']:<24} {c['risk_class']:<6} {c['decision_safe_limit']['tolerance_0.05']:<6} {f['name']}")
        print("\nusage: python analysis/query_knowledge_base.py <fault id> <level 1-5> [--asset lithium_ion_cells]")
    else:
        for key, value in lookup(args[0], int(args[1]), asset=asset, kb=kb).items():
            print(f"{key:<28} {value}")
