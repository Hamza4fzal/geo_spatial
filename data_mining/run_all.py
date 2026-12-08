"""Run the whole data-mining workflow, step by step, and write every result to results/.

    python data_mining/run_all.py

Each step can also be run on its own (after step 1), e.g.  python data_mining/step3_clustering.py
Takes about one minute.
"""

from __future__ import annotations

import time

import step1_preprocessing
import step2_exploration
import step3_clustering
import step4_association_rules
import step5_classification
import step6_anomaly_detection
import step7_vulnerability_index
from common import RESULTS

STEPS = [step1_preprocessing, step2_exploration, step3_clustering, step4_association_rules,
         step5_classification, step6_anomaly_detection, step7_vulnerability_index]

if __name__ == "__main__":
    (RESULTS / "summary.json").unlink(missing_ok=True)   # start from a clean summary
    start = time.time()
    for step in STEPS:
        t = time.time()
        step.main()
        print(f"        ({time.time() - t:.1f} s)")
    print(f"done in {time.time() - start:.0f} s -> {RESULTS}")
