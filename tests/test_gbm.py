import numpy as np

from digital_twin.data import gbm


def test_recurrence_coverage_counts_selected_labels_only():
    rec = np.zeros((10, 10, 10), int)
    rec[2:4, 2:4, 2:4] = 3          # enhancing: 8 voxels
    rec[6:8, 6:8, 6:8] = 2          # edema: ignored by default
    rec[0, 0, 0] = 4                # cavity: ignored
    plan = np.zeros_like(rec, bool)
    plan[2:4, 2:4, 2] = True        # covers half of the enhancing voxels
    pt = {"recurrence_preop": rec, "x_plan": plan}
    assert gbm.recurrence_coverage(pt, "x") == 0.5
    assert np.isnan(gbm.recurrence_coverage({"recurrence_preop": rec * 0, "x_plan": plan}, "x"))
