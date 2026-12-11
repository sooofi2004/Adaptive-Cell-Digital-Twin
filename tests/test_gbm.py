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


def test_load_patient_rounds_float_labels(tmp_path):
    import nibabel as nib

    lab = np.zeros((4, 4, 4))
    lab[1, 1, 1], lab[2, 2, 2] = 1.00000002, 3.00000006
    ones = np.ones((4, 4, 4))
    for name, arr in (("tumor_seg", lab), ("recurrence_preop", lab), ("t1c_bet_mask", ones),
                      ("wm_pbmap", ones), ("gm_pbmap", ones * 0), ("csf_pbmap", ones * 0),
                      ("standard_plan", ones)):
        nib.save(nib.Nifti1Image(arr, np.eye(4)), str(tmp_path / f"{name}.nii.gz"))
    pt = gbm.load_patient(tmp_path)
    assert pt["tumor_seg"].dtype == np.int16 and int((pt["tumor_seg"] == 3).sum()) == 1
