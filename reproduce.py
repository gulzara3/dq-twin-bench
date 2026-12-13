"""Run the analysis and the checks in one step.

Usage:
    python reproduce.py             # numbers of the paper, knowledge base, checks of the quoted numbers
    python reproduce.py --figures   # also redraw Figs. 1 and 3 to 13 and Figs. S1 to S45
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
steps = [
    ("Numbers and tables of the paper", ["analysis/paper_numbers.py"]),
    ("Knowledge base rebuilt from the results", ["analysis/build_knowledge_base.py", "--check"]),
    ("Checks of the quoted numbers", ["analysis/verify_claims.py", "--quiet"]),
]
if "--figures" in sys.argv:
    steps += [
        ("Figure 1", ["analysis/make_fig01_framework.py"]),
        ("Figures 3 to 12 and S1 to S45", ["analysis/make_figures.py"]),
        ("Figure 13", ["analysis/make_fig13_decision_map.py"]),
    ]
for title, cmd in steps:
    print(f"\n=== {title} ===", flush=True)
    code = subprocess.call([sys.executable, *cmd], cwd=HERE)
    if code:
        sys.exit(code)
print("\nAll steps finished.")
