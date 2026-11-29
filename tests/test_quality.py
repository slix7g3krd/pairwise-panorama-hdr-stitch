"""六个修复点的算法质量回归测试。

契约测试只验证“返回非 None”；这里用带已知真值的合成数据验证修复确实
消除了题目描述的失效现象（双线、断续光轨、色温跳变、暗角反转、极点漩涡、
拼接曝光跳变）。
"""

import cv2
import numpy as np

import imaging.pano as P


# ---------- 1. 曝光对齐配准 ----------

def test_alignment_recovers_known_shift_and_gain():
    h, w = 120, 160
    base = P._make_textured_base(h, w, 3)
    shifts = [(1.6, -0.9), (0.0, 0.0), (-1.2, 0.7)]
    gains = [0.5, 1.0, 2.0]
    imgs = []
    for (dx, dy), g in zip(shifts, gains):
        im = cv2.warpAffine(base * g, P._translation_matrix(dx, dy), (w, h),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        imgs.append(np.clip(im, 0, 1))
    reg = P.pno_exposure_align_register({"images": imgs, "ref_index": 1})

    # 辐射增益真值：参考/当前
    for k, g_true in enumerate(gains[::-1]):
        assert abs(float(reg["gains"][k]) - g_true) < 0.15
    # 几何配准后残差显著下降
    for k in (0, 2):
        before = np.abs(P._gray(imgs[k] * reg["gains"][k])
                        - P._gray(imgs[1])).mean()
        after = np.abs(P._gray(reg["aligned"][k]) - P._gray(imgs[1])).mean()
        assert after < before * 0.7


def test_eave_edge_has_no_double_line_after_registration():
    # 屋檐边缘在配准后不应出现双峰（双线鬼影）
    reg = P.pno_exposure_align_register(P._smoke_payload())
    h = reg["reference"].shape[0]
    edge_row = int(h * 0.47)
    profile = P._gray(reg["aligned"][0])[edge_row - 6:edge_row + 6, :].mean(axis=1)
    peaks = ((profile[1:-1] > profile[:-2]) & (profile[1:-1] > profile[2:])).sum()
    assert peaks <= 2


# ---------- 2. 运动掩膜去鬼影 ----------

def test_motion_mask_catches_moving_headlight():
    payload = P._smoke_payload()
    h, w = payload["images"][0].shape[:2]
    dg = P.pno_motion_mask_deghost(payload)
    region = dg["motion_mask"][int(h * 0.65):int(h * 0.8),
                                int(w * 0.2):int(w * 0.85)]
    assert region.sum() > 5
    assert np.isfinite(dg["fused"]).all()


def test_no_dashed_headlight_trail_in_fusion():
    dg = P.pno_motion_mask_deghost(P._smoke_payload())
    bright = (P._gray(dg["fused"]) > 0.6).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    big = sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4)
    assert big <= 3  # 不再沿时间轴留下一串断续亮点


# ---------- 3. 全局白平衡 ----------

def test_global_white_balance_unifies_opposite_tints():
    base = P._make_textured_base(120, 160, 3)
    tint_a = np.clip(base * np.array([1.3, 1.0, 0.75], np.float32), 0, 1)
    tint_b = np.clip(base * np.array([0.75, 1.0, 1.3], np.float32), 0, 1)
    before = abs(tint_a.reshape(-1, 3).mean(0)
                 - tint_b.reshape(-1, 3).mean(0)).max()
    wb = P.pno_global_white_balance({"images": [[tint_a], [tint_b]]})
    ca = wb["corrected_tiles"][0][0]
    cb = wb["corrected_tiles"][1][0]
    after = abs(ca.reshape(-1, 3).mean(0) - cb.reshape(-1, 3).mean(0)).max()
    assert after < before * 0.4  # seam 两侧色温跳变被消除


# ---------- 4. 暗角参数标定 ----------

def test_vignette_calibration_recovers_known_polynomial():
    h, w = 120, 160
    r, _ = P._radial_grid(h, w)
    true_coef = np.array([1.0, -0.22, 0.06], np.float32)
    field = sum(c * r ** (2 * k) for k, c in enumerate(true_coef))
    flat = np.clip(P._make_textured_base(h, w, 3) + 0.3, 0, 1)
    imgs = [np.clip(flat * field[:, :, None], 0, 1) for _ in range(3)]
    cal = P.pno_vignette_param_calib(
        {"images": imgs, "apertures": ["f2.8"] * 3, "poly_order": 2})
    assert np.abs(cal["models"]["f2.8"]["coeffs"] - true_coef).max() < 0.08
    corr = cal["corrected_images"][0]
    center = corr[h // 2, w // 2].mean()
    corner = corr[:8, :8].mean()
    assert corner <= center * 1.08  # 四角不会比中心还亮（无亮度反转）


def test_vignette_per_aperture_no_concentric_rings():
    h, w = 120, 160
    r, _ = P._radial_grid(h, w)
    flat = np.clip(P._make_textured_base(h, w, 3) + 0.3, 0, 1)
    f1 = 1.0 - 0.3 * r ** 2
    f2 = 1.0 - 0.45 * r ** 2 + 0.1 * r ** 4
    cal = P.pno_vignette_param_calib({
        "images": [np.clip(flat * f1[:, :, None], 0, 1),
                   np.clip(flat * f2[:, :, None], 0, 1)],
        "apertures": ["f2.8", "f8"], "poly_order": 2})
    assert set(cal["models"].keys()) == {"f2.8", "f8"}
    radial = P._gray(cal["corrected_images"][1])
    profile = [radial[(r >= t) & (r < t + 0.1)].mean()
               for t in np.arange(0, 1.3, 0.1)]
    assert np.var(profile) < 0.02  # 径向亮度平直，无同心环


# ---------- 5. 极区采样补偿 ----------

def test_polar_compensation_removes_zenith_swirl():
    payload = P._smoke_erp_payload()
    erp = payload["erp"]
    out = P.pno_polar_sampling_comp(payload)
    assert out["erp"].shape == erp.shape
    assert np.isfinite(out["erp"]).all()
    # 极点行方差下降（漩涡被压平）
    assert out["erp"][:2].var() <= erp[:2].var()
    assert out["polar_mask"][:3].mean() > 0.5
    # 赤道带保持不变
    h = erp.shape[0]
    band = slice(int(h * 0.42), int(h * 0.58))
    assert np.abs(erp[band] - out["erp"][band]).max() < 1e-5


def test_polar_compensation_breaks_controlled_swirl_pattern():
    # 注入在极点收敛的经度条纹，补偿后极帽方差应大幅下降、极点行近常数
    import math
    h, w = 200, 400
    erp = np.zeros((h, w, 3), np.float32)
    cols = np.arange(w)
    for y in range(h):
        lat = math.pi / 2 - math.pi * y / (h - 1)
        stripe = 0.3 + 0.25 * np.sin(2 * math.pi * 8 * cols / w) * abs(
            math.sin(lat)) ** 2
        erp[y, :, :] = stripe[:, None]
    cap_row = int((0.5 - 80 / 180) * h)
    out = P.pno_polar_sampling_comp(
        {"erp": erp, "cap_lat_deg": 80.0, "blur_sigma": 4.0})
    before = erp[:cap_row].var()
    after = out["erp"][:cap_row].var()
    assert after < before * 0.5          # 极帽漩涡能量被压到一半以下
    assert out["erp"][0].std() < 0.02    # 极点行收敛为单点
    # 赤道带严格不变
    equator = slice(int(h * 0.42), int(h * 0.58))
    assert np.abs(erp[equator] - out["erp"][equator]).max() < 1e-5


# ---------- 6. 拼接曝光一致性 ----------

def test_stitch_exposure_consistency_overlap_residual():
    st = P._smoke_stitch_payload()
    ec = P.pno_stitch_exposure_consistency(st)
    ratio = float(ec["gains"][0] / ec["gains"][1])
    assert abs(ratio - 1.6) < 0.25  # tile2 ≈ 1.6 × tile1
    m = st["overlaps"][0][2].astype(bool)
    before = abs(P._gray(st["tiles"][0])[m].mean()
                 - P._gray(st["tiles"][1])[m].mean())
    after = abs(P._gray(ec["corrected_tiles"][0])[m].mean()
                - P._gray(ec["corrected_tiles"][1])[m].mean())
    assert after < before * 0.5


def test_multi_camera_global_exposure_level():
    base = P._make_textured_base(80, 100, 9) * 0.5
    tiles = [np.clip(base * g, 0, 1) for g in (1.0, 1.6, 0.7)]
    h, w = base.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[:, w // 3:2 * w // 3] = 1
    ov = [(0, 1, mask, mask), (1, 2, mask, mask)]
    ec = P.pno_stitch_exposure_consistency({"tiles": tiles, "overlaps": ov})
    means = [P._gray(t)[mask.astype(bool)].mean()
             for t in ec["corrected_tiles"]]
    assert max(means) - min(means) < 0.08


# ---------- 7. seam 与端到端流水线 ----------

def test_seam_path_spans_rows_and_blends():
    se = P.pno_seam_path_recompute(P._smoke_seam_payload())
    assert len(se["path"]) == 80
    assert np.isfinite(se["path"]).all()
    assert 0.0 <= se["blend_weight_a"].min() <= se["blend_weight_a"].max() <= 1.0
    assert np.isfinite(se["blended"]).all()


def test_end_to_end_pipeline_valid_and_deterministic():
    built = P.build_pano()
    erp = built["erp"]
    assert erp.shape[1] == 2 * erp.shape[0]
    assert np.isfinite(erp).all()
    assert P.validate_pano({"erp": erp})["valid"]
    audit = P.audit_pano({"erp": erp, "registration_ok": True,
                          "deghost_ok": True, "vignette_ok": True,
                          "exposure_ok": True})
    assert audit["ok"]
    det = P.determinism_pano()
    assert det["deterministic"]
    assert det["max_abs_diff"] < 1e-7


def test_pipeline_six_fixes_all_represented():
    built = P.build_pano()
    # 六个修复点的产物都应在流水线结果中可追溯
    assert built["white_balance_gain"].shape == (3,)
    assert built["exposure_gains"].shape[0] == built["camera_count"]
    assert str(next(iter(built["vignette_models"]))).startswith("f/")
    assert built["polar"]["polar_mask"].sum() > 0
    assert len(built["motion_fractions"]) == built["camera_count"]
    assert built["seam"] is not None and len(built["seam"]["path"]) > 0


def test_uniform_inputs_do_not_crash_ecc_fallback():
    # 全黑/全饱和时 ECC 不收敛，必须走平移/单位阵回退且不产生 NaN
    for fill in (0.0, 1.0):
        imgs = [np.full((40, 50, 3), fill, np.float32) for _ in range(3)]
        reg = P.pno_exposure_align_register({"images": imgs})
        assert np.isfinite(reg["warps"]).all()
        dg = P.pno_motion_mask_deghost({"images": imgs})
        assert np.isfinite(dg["fused"]).all()
        cal = P.pno_vignette_param_calib({"images": imgs, "poly_order": 2})
        assert all(np.isfinite(m["coeffs"]).all()
                   for m in cal["models"].values())
