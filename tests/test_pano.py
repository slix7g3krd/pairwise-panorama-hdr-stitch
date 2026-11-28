import pytest
import imaging.pano as mod

CASES = [
    ("pno_exposure_align_register", (1,)),
    ("pno_motion_mask_deghost", (1,)),
    ("pno_global_white_balance", (1,)),
    ("pno_vignette_param_calib", (1,)),
    ("pno_polar_sampling_comp", (1,)),
    ("pno_stitch_exposure_consistency", (1,)),
    ("pno_seam_path_recompute", (1,)),
    ("load_pano", (1,)),
    ("build_pano", (1,)),
    ("present_pano", (1,)),
    ("validate_pano", (1,)),
    ("metrics_pano", (1,)),
    ("audit_pano", (1,)),
    ("fallback_pano", (1,)),
    ("determinism_pano", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
