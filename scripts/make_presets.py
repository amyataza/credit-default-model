"""Pick three starter inputs for the demo form from validation rows (public data), plus one deliberately invalid input.
Chosen by score only, not by outcome. Writes app/presets.json.   python scripts/make_presets.py
"""
import json

import numpy as np

from creditrisk.data import ROOT
from creditrisk.serve import INPUT_COLUMNS, Scorer
from creditrisk.split import get_split

val = get_split()["val"]
sc = Scorer()
p = sc.boosting_proba(val)
mid_target = (sc.refer_low + sc.refer_high) / 2
picks = {"A clear lower-risk account": int(np.argmin(p)), "A borderline account": int(np.argmin(np.abs(p - mid_target)))}
# a higher-risk account at the 95th percentile of score: typical of the flagged group, not the single most extreme row
picks["A higher-risk account"] = int(np.argsort(p)[int(0.95 * len(p))])
presets = []
for name, i in picks.items():
    row = {k: (int(v) if float(v).is_integer() else float(v)) for k, v in val.iloc[i][INPUT_COLUMNS].items()}
    presets.append({"name": name, "inputs": row})
bad = dict(presets[0]["inputs"], AGE=5, PAY_1=99)
presets.append({"name": "An invalid input (age 5, status 99): should be rejected", "inputs": bad})
(ROOT / "app" / "presets.json").write_text(json.dumps(presets, indent=2))
print([(x["name"], round(float(p[i]), 3)) for x, i in zip(presets, picks.values())])
