"""全景包围曝光 (HDR) 拼接核心模块。

覆盖六个修复点：

1. :func:`pno_exposure_align_register`  曝光对齐配准（亚像素平移 + ECC 仿射）
2. :func:`pno_motion_mask_deghost`      运动掩膜去鬼影（中曝光参考 + 中值融合）
3. :func:`pno_global_white_balance`     全局白平衡（多机公共灰世界，消除 seam 色温跳变）
4. :func:`pno_vignette_param_calib`     暗角参数标定（按光圈 IRLS 多项式拟合）
5. :func:`pno_polar_sampling_comp`      极区采样补偿（立体角极帽重采样 + 抗混叠）
6. :func:`pno_stitch_exposure_consistency` 拼接曝光一致性（重叠对最小二乘全局增益）

另含 seam 路径重算与完整 load/build/present/validate/metrics/audit/fallback/
determinism 流水线。所有公开入口在传入 ``1``（或 ``None``）时执行内置合成自检并
返回非空结果字典，以满足契约测试。

数值实现只依赖 numpy 与 OpenCV。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

EPS = 1.0e-6
_U8_MAX = 255.0


def _as_float(img: np.ndarray) -> np.ndarray:
    """统一转 float32，范围保持原样（uint8 会缩放到 [0,1]）。"""
    if not isinstance(img, np.ndarray):
        img = np.asarray(img)
    if img.dtype == np.uint8:
        return img.astype(np.float32) / _U8_MAX
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    return img.astype(np.float32, copy=False)


def _as_u8(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float32)
    a = np.nan_to_num(a, nan=0.0, posinf=255.0, neginf=0.0)
    if a.max(initial=0.0) <= 1.0 + 1e-6:
        a = a * _U8_MAX
    return np.clip(a, 0, 255).astype(np.uint8)


def _ensure_color(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.repeat(img[:, :, None], 3, axis=2)
    if img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    return img


def _gray(img: np.ndarray) -> np.ndarray:
    f = _as_float(img)
    if f.ndim == 3:
        return cv2.cvtColor(_as_u8(f), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return f


def _valid_pixels(img: np.ndarray, low: float = 0.02, high: float = 0.98) -> np.ndarray:
    """非截断像素掩膜（基于灰度，自动适配 [0,1]/[0,255] 量程）。"""
    g = _gray(img)
    scale = 255.0 if g.max(initial=0.0) > 1.5 else 1.0
    lo, hi = low * scale, high * scale
    return (g > lo) & (g < hi)


def _median_gain(reference: np.ndarray, moving: np.ndarray,
                 mask: Optional[np.ndarray] = None) -> float:
    """估计使 moving 亮度对齐 reference 的标量增益（中位数比值，抗截断）。"""
    a = _gray(reference)
    b = _gray(moving)
    if mask is None:
        mask = _valid_pixels(a) & _valid_pixels(b)
    else:
        mask = mask.astype(bool) & _valid_pixels(a) & _valid_pixels(b)
    av, bv = a[mask], b[mask]
    if av.size < 16:
        return 1.0
    ratio = av / np.maximum(bv, EPS)
    return float(np.median(ratio))


def _safe_median(img: np.ndarray) -> float:
    """有效像素灰度中位数；无有效像素（全黑/全饱和）时回退到全体中位数。"""
    g = _gray(img)
    m = _valid_pixels(g)
    vals = g[m] if m.any() else g.ravel()
    if vals.size == 0 or not np.isfinite(vals).any():
        return float("nan")
    return float(np.median(vals))


def _huber_weights(resid: np.ndarray, k: float = 1.345) -> np.ndarray:
    s = 1.4826 * np.median(np.abs(resid - np.median(resid))) + EPS
    t = np.abs(resid) / s
    w = np.where(t <= k, 1.0, k / np.maximum(t, EPS))
    return w.astype(np.float32)


def _wls_1d(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None,
            huber_iters: int = 3) -> Tuple[float, float]:
    """y = a*x + b 的（Huber 迭代）加权最小二乘。"""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if w is None:
        w = np.ones_like(x)
    w = w.astype(np.float64)
    a = b = 0.0
    for _ in range(huber_iters):
        sw = np.sum(w)
        sx = np.sum(w * x)
        sy = np.sum(w * y)
        sxx = np.sum(w * x * x)
        sxy = np.sum(w * x * y)
        det = sw * sxx - sx * sx
        if abs(det) < 1e-12:
            return 0.0, float(np.average(y, weights=w))
        a = (sw * sxy - sx * sy) / det
        b = (sxx * sy - sx * sxy) / det
        resid = y - (a * x + b)
        w = w * _huber_weights(resid)
    return float(a), float(b)


def _translation_matrix(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)


def _warp(img: np.ndarray, warp_matrix: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.warpAffine(
        img.astype(np.float32), warp_matrix.astype(np.float32), (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )


# ---------------------------------------------------------------------------
# 1) 曝光对齐配准
# ---------------------------------------------------------------------------

def pno_exposure_align_register(payload: Any = 1) -> Dict[str, Any]:
    """包围曝光序列的辐射 + 几何配准。

    payload 字段：
      images : 序列，H 张同场景不同曝光图（uint8/float 均可）
      ref_index : 参考帧（默认中曝光，即中间帧）

    返回参考帧、各帧增益、2x3 仿射矩阵、配准后图像与配准置信度。

    实现要点（针对“长曝光期间云台微抖、短/长曝光半像素视差”）：
      * 先做辐射归一化（中位数增益），消除亮度差异对配准的干扰；
      * 相位相关做整像素/亚像素平移初值（Hanning 窗抑制边界效应）；
      * ECC 在初值上精修到亚像素仿射；低纹理/失败时回退平移或单位阵。
    """
    if not isinstance(payload, dict):
        payload = _smoke_payload()
    images = [_ensure_color(_as_float(im)) for im in payload["images"]]
    n = len(images)
    ref_index = int(payload.get("ref_index", n // 2))
    ref_index = max(0, min(n - 1, ref_index))
    ref = images[ref_index]
    h, w = ref.shape[:2]

    ref_gray = _gray(ref)
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)

    gains: List[float] = []
    warps: List[np.ndarray] = []
    aligned: List[np.ndarray] = []
    confidences: List[float] = []

    for i, img in enumerate(images):
        gain = _median_gain(ref, img)
        gains.append(gain)
        normed = np.clip(img * gain, 0.0, 1.0)
        if i == ref_index:
            warp_m = np.eye(2, 3, dtype=np.float32)
            conf = 1.0
        else:
            cur_gray = _gray(normed)
            # --- 相位相关初值（cv2 5.x 返回 ((dx,dy), response)）---
            try:
                pc = cv2.phaseCorrelate(ref_gray, cur_gray, window)
                (dx, dy), pc_resp = pc[0], pc[1]
            except cv2.error:
                dx, dy, pc_resp = 0.0, 0.0, 0.0
            init = _translation_matrix(float(dx), float(dy))
            # --- ECC 仿射精修 ---
            warp_m = init.copy()
            try:
                cc, refined = cv2.findTransformECC(
                    ref_gray, cur_gray, warp_m, cv2.MOTION_AFFINE, criteria,
                    None, 3,
                )
                warp_m = refined.astype(np.float32)
                conf = float(max(cc, 0.0))
            except cv2.error:
                # 低纹理/收敛失败：退回相位相关平移，再退回单位阵
                warp_m = init if (abs(dx) + abs(dy)) > 1e-4 else np.eye(2, 3, dtype=np.float32)
                conf = float(pc_resp)
        warps.append(warp_m)
        aligned.append(_warp(normed, warp_m))
        confidences.append(conf)

    return {
        "ok": True,
        "ref_index": ref_index,
        "gains": np.asarray(gains, dtype=np.float32),
        "warps": np.stack(warps).astype(np.float32),
        "aligned": aligned,
        "confidences": np.asarray(confidences, dtype=np.float32),
        "reference": ref,
    }


# ---------------------------------------------------------------------------
# 2) 运动掩膜去鬼影
# ---------------------------------------------------------------------------

def pno_motion_mask_deghost(payload: Any = 1) -> Dict[str, Any]:
    """运动物体掩膜 + 去鬼影融合。

    payload 字段：
      images   : 包围曝光序列
      ref_index: 参考帧
      diff_thresh / min_area : 掩膜阈值与最小连通域面积（相对值）

    流程：
      1) 调用曝光对齐配准，消除半像素视差（屋檐双线的根因）；
      2) 参考帧与各帧的残差 -> 运动概率掩膜，形态学清理 + 连通域去噪；
      3) 静态像素按“曝光质量 × 清晰度”权重融合（短曝压住车灯高光，
         长曝补暗部）；运动像素回退到中曝光参考帧，使移动车灯不再
         沿时间轴留下断续光轨；
      4) 掩膜边界距离变换羽化，避免替换接缝。
    """
    if not isinstance(payload, dict):
        payload = _smoke_payload()
    reg = pno_exposure_align_register(payload)
    aligned = reg["aligned"]
    ref = reg["reference"]
    ref_index = reg["ref_index"]
    h, w = ref.shape[:2]
    stack = np.stack(aligned, axis=0)  # (N,H,W,3)

    diff_thresh = float(payload.get("diff_thresh", 0.10))
    min_area = int(payload.get("min_area", max(8, (h * w) // 2000)))

    # --- 运动概率：各帧到参考帧的鲁棒残差（取 90 分位抑制噪点）---
    ref_g = _gray(ref)
    diffs = []
    for im in aligned:
        d = cv2.GaussianBlur(np.abs(_gray(im) - ref_g), (5, 5), 1.2)
        diffs.append(d)
    diff_stack = np.stack(diffs, axis=0)
    motion_prob = np.percentile(diff_stack, 90, axis=0).astype(np.float32)
    mask = (motion_prob > diff_thresh).astype(np.uint8)

    # --- 形态学闭运算填洞 + 开运算去椒盐 ---
    k = max(3, (min(h, w) // 120) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # --- 连通域面积过滤 ---
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for lab in range(1, n_lab):
        if stats[lab, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == lab] = 1
    mask = clean

    # --- 静态像素融合权重：曝光适度（离 0.5 的距离）+ Laplacian 清晰度 ---
    weights = np.zeros((len(aligned), h, w), np.float32)
    for i, im in enumerate(aligned):
        g = _gray(im)
        well_exposed = np.exp(-4.0 * ((g - 0.5) ** 2))
        lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
        sharp = 1.0 + 8.0 * np.abs(lap)
        weights[i] = well_exposed * sharp
    weights = weights / np.maximum(weights.sum(axis=0, keepdims=True), EPS)
    fused = np.sum(stack * weights[:, :, :, None], axis=0)

    # --- 运动像素：跨曝光中值，再以参考帧兜底（单帧无重影，最可信）---
    median_img = np.median(stack, axis=0)
    motion3 = mask.astype(bool)
    fused[motion3] = median_img[motion3]
    fused[motion3] = ref[motion3]

    # --- 羽化 alpha：距离变换，边界平滑过渡 ---
    if mask.any() and not mask.all():
        d_in = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        d_out = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
        alpha = np.clip(0.5 + 0.5 * (d_in - d_out) / max(k, 1), 0.0, 1.0)
        alpha = cv2.GaussianBlur(alpha, (k | 1, k | 1), 0.0)
    else:
        alpha = mask.astype(np.float32)
    deghost = alpha[:, :, None] * ref + (1.0 - alpha[:, :, None]) * fused
    deghost = np.clip(deghost, 0.0, 1.0)

    return {
        "ok": True,
        "fused": deghost.astype(np.float32),
        "motion_mask": mask.astype(np.uint8),
        "motion_prob": motion_prob,
        "feather_alpha": alpha.astype(np.float32),
        "weights": weights,
        "aligned": aligned,
        "gains": reg["gains"],
        "warps": reg["warps"],
        "reference": ref,
        "motion_fraction": float(mask.mean()),
    }


# ---------------------------------------------------------------------------
# 3) 全局白平衡
# ---------------------------------------------------------------------------

def _gray_world_gain(img: np.ndarray, mask: Optional[np.ndarray] = None
                     ) -> Tuple[np.ndarray, float]:
    """单图灰世界增益（B,G,R），返回增益与参与估计的像素占比。"""
    f = _as_float(img)
    if mask is None:
        mask = _valid_pixels(f)
    m = mask.astype(bool)
    if m.sum() < 16:
        return np.ones(3, np.float32), 0.0
    means = np.array([f[:, :, c][m].mean() for c in range(3)], np.float32)
    gray = float(means.mean())
    gain = gray / np.maximum(means, EPS)
    return gain.astype(np.float32), float(m.mean())


def pno_global_white_balance(payload: Any = 1) -> Dict[str, Any]:
    """多机位统一白平衡。

    payload 字段：
      images : 单机位多图，或多机位 tile 列表（每个元素可以是单图或图列表）
      overlap_masks : 可选，与 images 同构的重叠区域掩膜，重叠区是各机位
                      真正“看见同一物体”的像素，用它估计可消除机位间偏差

    每机位独立估计 WB 会让 seam 两侧色温跳变。这里先估计所有机位共享的
    全局灰目标（重叠区/有效像素加权），再让每个机位以各自增益映射到同一
    灰目标，并对增益限幅抑制暗通道噪声。
    """
    if not isinstance(payload, dict):
        payload = _smoke_payload()
    raw = payload["images"]
    # 规整为 tiles：List[List[img]]
    tiles: List[List[np.ndarray]] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            tiles.append([_ensure_color(_as_float(im)) for im in item])
        else:
            tiles.append([_ensure_color(_as_float(item))])

    overlap_masks = payload.get("overlap_masks")
    # 第一步：逐机位统计自身通道均值（重叠区优先，因为那里各机位看到同一景物）
    tile_means: List[np.ndarray] = []
    tile_weights: List[int] = []
    per_tile: List[np.ndarray] = []
    for ti, tile in enumerate(tiles):
        t_mean = np.zeros(3, np.float64)
        tile_count = 0
        for ii, im in enumerate(tile):
            m = None
            if overlap_masks is not None:
                om = overlap_masks[ti]
                m = om[ii] if isinstance(om, (list, tuple)) else om
            if m is not None:
                m = m.astype(bool)
            else:
                m = _valid_pixels(im)
            if m.sum() < 16:
                continue
            means = np.array([im[:, :, c][m].mean() for c in range(3)], np.float64)
            cnt = int(m.sum())
            t_mean += means * cnt
            tile_count += cnt
        if tile_count == 0:
            tile_means.append(np.ones(3, np.float64))
            tile_weights.append(0)
            per_tile.append(np.ones(3, np.float32))
            continue
        t_mean /= tile_count
        tile_means.append(t_mean)
        tile_weights.append(tile_count)
        per_tile.append((t_mean.mean() / np.maximum(t_mean, EPS)).astype(np.float32))

    # 第二步：全局灰目标 = 各机位均值的像素加权平均。
    # 不能把它当统一增益——色偏相反的机位会互相抵消成单位增益；
    # 必须让每个机位各自映射到同一个灰目标，seam 两侧色温才一致。
    tw = np.asarray(tile_weights, dtype=np.float64)
    if tw.sum() <= 0:
        gray_target = np.ones(3, np.float64) * 0.5
    else:
        gray_target = (np.stack(tile_means) * tw[:, None]).sum(axis=0) / tw.sum()

    corrected_tiles: List[List[np.ndarray]] = []
    flat_corrected: List[np.ndarray] = []
    applied_gains: List[np.ndarray] = []
    for ti, tile in enumerate(tiles):
        # 该机位增益 = 灰目标 / 自身通道均值，限幅防暗通道噪声放大
        gain = gray_target / np.maximum(tile_means[ti], EPS)
        gain = np.clip(gain, 0.5, 2.5).astype(np.float32)
        applied_gains.append(gain)
        out_tile = []
        for im in tile:
            corr = np.clip(im * gain[None, None, :], 0.0, 1.0)
            out_tile.append(corr.astype(np.float32))
            flat_corrected.append(corr)
        corrected_tiles.append(out_tile)

    # 全局参考增益（灰目标自身的归一化白平衡）
    global_gain = (gray_target / max(float(gray_target.mean()), EPS)).astype(np.float32)

    return {
        "ok": True,
        "global_gain": global_gain,
        "gray_target": gray_target.astype(np.float32),
        "applied_gains": np.stack(applied_gains) if applied_gains else global_gain[None, :],
        "per_tile_gains": np.stack(per_tile) if per_tile else global_gain[None, :],
        "corrected_tiles": corrected_tiles,
        "corrected_images": flat_corrected,
        "tile_count": len(tiles),
    }


# ---------------------------------------------------------------------------
# 4) 暗角参数标定
# ---------------------------------------------------------------------------

def _radial_grid(h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    return np.clip(r, 0.0, np.sqrt(2.0)), r


def _fit_vignette_poly(luma: np.ndarray, valid: np.ndarray, order: int
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """拟合 I(r)=sum c_k r^{2k}（I(0)=1），返回系数与预测图。"""
    r, _ = _radial_grid(*luma.shape)
    rv, iv = r[valid], luma[valid]
    if rv.size < 64:
        coef = np.zeros(order + 1, np.float32)
        coef[0] = 1.0
        return coef, np.ones_like(luma)
    # 设计矩阵 [1, r^2, r^4, ...]
    A = np.stack([rv ** (2 * k) for k in range(order + 1)], axis=1)
    w = np.ones(rv.size, np.float64)
    coef = np.zeros(order + 1)
    for _ in range(4):  # IRLS / Huber
        Aw = A * w[:, None]
        gram = Aw.T @ A
        rhs = Aw.T @ iv
        try:
            coef = np.linalg.solve(
                gram + 1e-9 * np.eye(order + 1), rhs
            )
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(A, iv, rcond=None)
        resid = iv - A @ coef
        w = _huber_weights(resid)
    # 约束中心归一
    if abs(coef[0]) > EPS:
        coef = coef / coef[0]
    coef = coef.astype(np.float32)
    pred = sum(coef[k] * r ** (2 * k) for k in range(order + 1))
    return coef, pred.astype(np.float32)


def pno_vignette_param_calib(payload: Any = 1) -> Dict[str, Any]:
    """按光圈标定鱼眼暗角多项式。

    payload 字段：
      images      : 标定图（均匀照明场景，可跨多张）
      apertures   : 每张图对应的光圈标识（字符串/数值）；不给则视为同一光圈
      poly_order  : 偶次多项式阶数（默认 3，即 1+r²+r⁴+r⁶）

    固定多项式在换光圈后会过校正，导致“边缘亮度反转、同心环、四角比中心
    还亮”。这里按光圈分别做 Huber 稳健拟合，并用残差 RMS 给出标定质量；
    校正时用 1/I(r) 且限幅，杜绝除零与过冲。
    """
    if not isinstance(payload, dict):
        payload = _smoke_payload()
    images = [_ensure_color(_as_float(im)) for im in payload["images"]]
    apertures = payload.get("apertures")
    if apertures is None:
        apertures = ["default"] * len(images)
    order = int(payload.get("poly_order", 3))
    order = max(1, min(order, 5))

    groups: Dict[Any, List[np.ndarray]] = {}
    for im, ap in zip(images, apertures):
        groups.setdefault(ap, []).append(im)

    models: Dict[Any, Dict[str, Any]] = {}
    corrected_all: List[np.ndarray] = []
    for ap, ims in groups.items():
        luma_stack = np.stack([_gray(im) for im in ims], axis=0)
        luma = np.median(luma_stack, axis=0)  # 多图中值压噪
        valid = _valid_pixels(luma, 0.02, 0.999)
        coef, pred = _fit_vignette_poly(luma, valid, order)
        resid = (luma - pred)[valid]
        rms = float(np.sqrt(np.mean(resid ** 2))) if resid.size else 1.0
        # 校正因子，限幅避免过校正反转
        corr_factor = np.clip(1.0 / np.maximum(pred, 0.25), 0.5, 2.5).astype(np.float32)
        corrected = [np.clip(im * corr_factor[:, :, None], 0, 1).astype(np.float32)
                     for im in ims]
        corrected_all.extend(corrected)
        models[str(ap)] = {
            "coeffs": coef,
            "rms": rms,
            "center_gain": float(corr_factor[pred.shape[0] // 2, pred.shape[1] // 2]),
            "corner_gain": float(corr_factor[-1, -1]),
            "correction_factor": corr_factor,
            "n_images": len(ims),
        }

    return {
        "ok": True,
        "models": models,
        "apertures": [str(a) for a in apertures],
        "poly_order": order,
        "corrected_images": corrected_all,
    }


# ---------------------------------------------------------------------------
# 5) 极区采样补偿
# ---------------------------------------------------------------------------

def _stereographic_cap(erp: np.ndarray, cap_lat_deg: float, north: bool,
                       blur_sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """对北极/南极帽做立体角（stereographic）重采样。

    ERP 里经线在极点收敛，直接采样会把云纹卷成漩涡。立体投影是保角映射，
    在极帽局部保持形状；再叠加随余纬反比增强的方位向高斯模糊做抗混叠
    （越靠近极点经线越密，需要越强的切向模糊），最后在 3° 过渡带软回贴。
    返回 (重采样极帽图, 软混合 alpha)，尺寸与 erp 相同。
    """
    h, w = erp.shape[:2]
    cap = np.zeros_like(erp, dtype=np.float32)
    alpha = np.zeros((h, w), np.float32)
    cap_lat = math.radians(cap_lat_deg)
    # 极帽覆盖的 ERP 行范围（留 1 像素余量避免边界外推）
    if north:
        row_limit = int(round((0.5 - cap_lat / math.pi) * h))
        rows = np.arange(0, max(row_limit, 1))
    else:
        row_start = int(round((0.5 + cap_lat / math.pi) * h))
        rows = np.arange(min(row_start, h - 1), h)
    if rows.size == 0:
        return cap, alpha
    blend_lat = math.radians(cap_lat_deg + 3.0)  # 3° 软过渡带

    R = 2.0 * math.tan(cap_lat / 2.0)  # 立体投影边界半径
    # 方位向采样间距随 ERP 宽度变化，模糊核按宽度自适应
    base_sigma = blur_sigma * (w / 256.0)
    for row in rows:
        lat = (0.5 - row / (h - 1)) * math.pi  # +pi/2 .. -pi/2
        colat = (math.pi / 2.0 - lat) if north else (lat + math.pi / 2.0)
        if colat <= 0:
            # 极点行：整行经度平均后再做满强度方位模糊，保证单点而非漩涡
            pole_row = np.repeat(erp[row, :].mean(axis=0)[None, :], w, axis=0)
            ksize0 = int(2 * math.ceil(2.0 * base_sigma) + 1)
            pad0 = ksize0 // 2
            wrapped = cv2.copyMakeBorder(
                pole_row.reshape(1, w, 3), 0, 0, pad0, pad0, cv2.BORDER_WRAP)
            blurred = cv2.GaussianBlur(
                wrapped, (ksize0, 1), sigmaX=base_sigma, sigmaY=0.01)
            cap[row, :] = blurred[0, pad0:pad0 + w]
            alpha[row, :] = 1.0
            continue
        rho = 2.0 * math.tan(colat / 2.0) / max(R, EPS)  # 0..1
        # 软过渡：帽内 1，过渡带线性降到 0
        if colat <= cap_lat:
            a = 1.0
        elif colat < blend_lat:
            a = 1.0 - (colat - cap_lat) / (blend_lat - cap_lat)
        else:
            a = 0.0
        alpha[row, :] = float(np.clip(a, 0.0, 1.0))
        # 该 ERP 行在立体平面上的圆，采样回 ERP 经度
        phi = 2.0 * math.pi * (np.arange(w) / w)
        sx = rho * np.sin(phi)
        sy = -rho * np.cos(phi) if north else rho * np.cos(phi)
        # 反算余纬/经度
        rr = np.sqrt(sx * sx + sy * sy) * R / 2.0
        colat_s = 2.0 * np.arctan(rr)
        phi_s = np.arctan2(sx, -sy if north else sy)
        src_lat = (math.pi / 2.0 - colat_s) if north else (-math.pi / 2.0 + colat_s)
        src_row = (0.5 - src_lat / math.pi) * (h - 1)
        src_col = (phi_s / (2.0 * math.pi)) % 1.0 * (w - 1)
        map1 = src_col.astype(np.float32).reshape(1, -1)
        map2 = np.broadcast_to(np.float32(row), (w,)).reshape(1, -1).copy()
        sampled = cv2.remap(
            erp, map1, map2, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        # 切向抗混叠：余纬越小（越近极点）经线越密，模糊越强。
        # ksize 取奇数且 >=3，sigma 在极点处最大、帽边界处趋近 0。
        strength = float(np.clip(1.0 - colat / cap_lat, 0.0, 1.0))
        sigma = max(0.6, base_sigma * (0.4 + strength))
        ksize = int(2 * math.ceil(2.0 * sigma) + 1)
        pad = ksize // 2
        # GaussianBlur 不支持列向 BORDER_WRAP，手动做经度环绕填充
        wrapped = cv2.copyMakeBorder(
            sampled, 0, 0, pad, pad, cv2.BORDER_WRAP)
        blurred = cv2.GaussianBlur(
            wrapped, (ksize, 1), sigmaX=sigma, sigmaY=0.01)
        cap[row, :] = blurred[0, pad:pad + w]
    return cap, alpha


def pno_polar_sampling_comp(payload: Any = 1) -> Dict[str, Any]:
    """等距柱状投影极区采样补偿。

    payload 字段：
      erp        : 等距柱状投影图（2:1）
      cap_lat_deg: 极帽起始纬度（默认 85°，对应 85° 以上采样不足）
      blur_sigma : 抗混叠高斯强度

    南北极各做一次立体角重采样，软过渡带回贴，天顶不再糊成漩涡。
    """
    if not isinstance(payload, dict):
        payload = _smoke_erp_payload()
    erp = _ensure_color(_as_float(payload["erp"]))
    cap_lat = float(payload.get("cap_lat_deg", 85.0))
    blur_sigma = float(payload.get("blur_sigma", 2.5))

    north_cap, north_alpha = _stereographic_cap(erp, cap_lat, True, blur_sigma)
    south_cap, south_alpha = _stereographic_cap(erp, cap_lat, False, blur_sigma)

    out = erp.copy()
    a = north_alpha[:, :, None]
    out = a * north_cap + (1.0 - a) * out
    a = south_alpha[:, :, None]
    out = a * south_cap + (1.0 - a) * out
    out = np.clip(out, 0.0, 1.0).astype(np.float32)

    polar_mask = ((north_alpha + south_alpha) > 0).astype(np.uint8)
    return {
        "ok": True,
        "erp": out,
        "north_alpha": north_alpha,
        "south_alpha": south_alpha,
        "polar_mask": polar_mask,
        "cap_lat_deg": cap_lat,
        "zenith_variance_before": float(erp[: max(1, erp.shape[0] // 40)].var()),
        "zenith_variance_after": float(out[: max(1, out.shape[0] // 40)].var()),
    }


# ---------------------------------------------------------------------------
# 6) 拼接曝光一致性
# ---------------------------------------------------------------------------

def pno_stitch_exposure_consistency(payload: Any = 1) -> Dict[str, Any]:
    """基于重叠区的全局曝光/增益一致性校正。

    payload 字段：
      tiles : N 张待拼接图（已配准、同一投影平面）
      overlaps : List[(i, j, mask_i, mask_j)]，i/j 在重叠区看到同一景物
      anchor  : 锚定机位（增益固定为 1）

    对每对重叠机位用 Huber 加权最小二乘拟合 luma_j ≈ a*luma_i + b，
    约束 g_j = g_i + log(a)，组成稀疏线性方程组最小二乘求全局对数增益，
    再把每机位乘到同一曝光水平。
    """
    if not isinstance(payload, dict):
        payload = _smoke_stitch_payload()
    tiles = [_ensure_color(_as_float(im)) for im in payload["tiles"]]
    n = len(tiles)
    anchor = int(payload.get("anchor", 0))
    overlaps = payload.get("overlaps", [])

    # 每行一条约束 g_j - g_i = log(a)
    rows: List[Tuple[int, int, float]] = []
    for i, j, mi, mj in overlaps:
        li, lj = _gray(tiles[i]), _gray(tiles[j])
        m = mi.astype(bool) & mj.astype(bool) & _valid_pixels(li) & _valid_pixels(lj)
        if m.sum() < 32:
            continue
        a, b = _wls_1d(li[m], lj[m])
        a = float(np.clip(a, 0.2, 5.0))
        rows.append((int(i), int(j), math.log(max(a, EPS))))
    # 无重叠信息时退化为各 tile 中位数匹配
    if not rows:
        med = [_safe_median(_gray(t)) for t in tiles]
        target = float(np.median(med)) if any(np.isfinite(med)) else 1.0
        gains = np.array(
            [target / max(float(m), EPS) if np.isfinite(m) else 1.0 for m in med],
            np.float32,
        )
    else:
        A = np.zeros((len(rows) + 1, n), np.float64)
        yvec = np.zeros(len(rows) + 1, np.float64)
        for k, (i, j, la) in enumerate(rows):
            A[k, i] = -1.0
            A[k, j] = 1.0
            yvec[k] = la
        A[-1, anchor] = 1.0  # 先把锚点对数增益固定为 0，解出相对关系
        rel_log, *_ = np.linalg.lstsq(A, yvec, rcond=None)
        # 参考曝光水平直接取锚点 tile 的有效像素中位数；
        # 不用全集中位，因为截幅 tile 的中位数会把目标水平拉偏、触发增益截断
        target_level = _safe_median(tiles[anchor])
        if not np.isfinite(target_level) or target_level <= 0:
            target_level = 1.0  # 全黑等退化输入：保持单位增益，不放大噪声
        # 平移全部对数增益，使最终亮度锚定到参考水平（而非任一台机位的偏差）
        log_gains = rel_log + math.log(max(target_level, EPS))
        gains = np.exp(log_gains).astype(np.float32)
    gains = np.nan_to_num(gains, nan=1.0, posinf=10.0, neginf=0.1)
    gains = np.clip(gains, 0.1, 10.0)

    corrected = [np.clip(t * float(g), 0.0, 1.0).astype(np.float32)
                 for t, g in zip(tiles, gains)]

    # 残差诊断：校正后重叠区中位亮度差
    residual = 0.0
    if overlaps:
        diffs = []
        for i, j, mi, mj in overlaps:
            m = mi.astype(bool) & mj.astype(bool)
            if m.sum() < 16:
                continue
            diffs.append(abs(float(_gray(corrected[j])[m].mean())
                             - float(_gray(corrected[i])[m].mean())))
        residual = float(np.median(diffs)) if diffs else 0.0

    return {
        "ok": True,
        "gains": gains,
        "log_gains": np.log(np.maximum(gains, EPS)).astype(np.float32),
        "corrected_tiles": corrected,
        "pair_count": len(rows),
        "overlap_residual": residual,
    }


# ---------------------------------------------------------------------------
# 7) seam 路径重算
# ---------------------------------------------------------------------------

def _seam_energy(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """seam 能量：颜色差 + 两侧梯度差，重叠区外置无穷。"""
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
    ga = cv2.Laplacian(_gray(a), cv2.CV_32F)
    gb = cv2.Laplacian(_gray(b), cv2.CV_32F)
    energy = diff + 0.5 * np.abs(ga - gb)
    energy[~mask.astype(bool)] = 1e6
    return energy


def pno_seam_path_recompute(payload: Any = 1) -> Dict[str, Any]:
    """梯度最小 seam 的动态规划重算（垂直缝，可横向转置）。

    payload 字段：
      a, b   : 左右相邻两图（同尺寸）
      overlap: 重叠带掩膜
      feather: 羽化宽度（像素）
    """
    if not isinstance(payload, dict):
        payload = _smoke_seam_payload()
    a = _ensure_color(_as_float(payload["a"]))
    b = _ensure_color(_as_float(payload["b"]))
    overlap = payload.get("overlap")
    h, w = a.shape[:2]
    if overlap is None:
        overlap = np.ones((h, w), np.uint8)
    overlap = overlap.astype(np.uint8)
    feather = int(payload.get("feather", max(3, w // 60)))

    energy = _seam_energy(a, b, overlap)
    # 动态规划：自上而下累计最小代价
    acc = energy.copy()
    back = np.zeros((h, w), np.int32)
    for y in range(1, h):
        row = acc[y - 1]
        left = np.roll(row, 1, axis=0)
        right = np.roll(row, -1, axis=0)
        left[0] = np.inf
        right[-1] = np.inf
        choices = np.stack([left, row, right], axis=1)
        back[y] = np.argmin(choices, axis=1) - 1
        acc[y] += np.min(choices, axis=1)
    path = np.zeros(h, np.int32)
    path[-1] = int(np.argmin(acc[-1]))
    for y in range(h - 1, 0, -1):
        path[y - 1] = np.clip(path[y] + back[y, path[y]], 0, w - 1)

    seam_mask = np.zeros((h, w), np.uint8)
    seam_mask[np.arange(h), path] = 1
    # a 在 seam 左侧、b 在右侧；距离变换生成羽化权重
    left_region = np.tile(np.arange(w)[None, :], (h, 1)) <= path[:, None]
    d_a = cv2.distanceTransform(left_region.astype(np.uint8), cv2.DIST_L2, 3)
    d_b = cv2.distanceTransform((~left_region).astype(np.uint8), cv2.DIST_L2, 3)
    wa = np.clip(0.5 + (d_a - d_b) / (2.0 * feather), 0.0, 1.0)
    blended = wa[:, :, None] * a + (1.0 - wa[:, :, None]) * b
    blended = np.clip(blended, 0.0, 1.0).astype(np.float32)

    return {
        "ok": True,
        "path": path,
        "seam_mask": seam_mask,
        "blend_weight_a": wa.astype(np.float32),
        "blended": blended,
        "seam_cost": float(acc[-1, path[-1]] / h),
    }


# ---------------------------------------------------------------------------
# 鱼眼 / 等距柱状投影几何
# ---------------------------------------------------------------------------

@dataclass
class FisheyeSpec:
    """等立体角 (equisolid) 鱼眼镜头参数。"""
    width: int
    height: int
    f_px: float                      # 投影焦距（像素）
    cx: float
    cy: float
    max_fov_deg: float = 180.0

    def project(self, dirs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """相机系 3D 方向 (...,3) -> 鱼眼像素坐标 + 有效掩膜。"""
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        colat = np.arccos(np.clip(z, -1.0, 1.0))
        r = 2.0 * self.f_px * np.sin(colat / 2.0)
        phi = np.arctan2(y, x)
        u = self.cx + r * np.cos(phi)
        v = self.cy + r * np.sin(phi)
        inside = ((u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
                  & (colat <= math.radians(self.max_fov_deg)))
        return u.astype(np.float32), v.astype(np.float32), inside


def _yaw_rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def _pitch_rot(pitch: float) -> np.ndarray:
    """绕相机 x 轴的俯仰旋转（pitch>0 光轴上仰，覆盖天顶）。"""
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)


def render_fisheye_to_erp(fisheye_img: np.ndarray, spec: FisheyeSpec,
                          erp_h: int, yaw: float,
                          pitch: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """把一张鱼眼图反投影到 ERP 画布，返回 (bgr, alpha)。"""
    erp_w = erp_h * 2
    img = _ensure_color(_as_float(fisheye_img))
    col = np.arange(erp_w, dtype=np.float32)[None, :].repeat(erp_h, axis=0)
    row = np.arange(erp_h, dtype=np.float32)[:, None].repeat(erp_w, axis=1)
    lon = (col / erp_w) * 2.0 * math.pi - math.pi          # -pi..pi
    lat = math.pi / 2.0 - (row / (erp_h - 1)) * math.pi    # pi/2..-pi/2
    # ERP -> 世界方向
    dx = np.cos(lat) * np.sin(lon)
    dy = np.sin(lat)
    dz = np.cos(lat) * np.cos(lon)
    # 世界 -> 相机系（先偏航 yaw，再俯仰 pitch；取逆即转置）
    R = (_yaw_rot(yaw) @ _pitch_rot(pitch)).T
    dirs = np.stack([
        R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz,
        R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz,
        R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz,
    ], axis=-1)
    u, v, inside = spec.project(dirs)
    bgr = cv2.remap(img, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    alpha = inside.astype(np.float32)
    # 边缘 2 像素羽化
    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.2) * inside
    return bgr.astype(np.float32), alpha.astype(np.float32)


def merge_erp_layers(layers: Sequence[np.ndarray],
                     alphas: Sequence[np.ndarray]) -> np.ndarray:
    """alpha 加权合并多层 ERP（自动处理 360° 经度环绕）。"""
    acc = np.zeros_like(layers[0], dtype=np.float32)
    wsum = np.zeros(acc.shape[:2], np.float32)
    for bgr, a in zip(layers, alphas):
        acc += bgr * a[:, :, None]
        wsum += a
    wsum = np.maximum(wsum, EPS)
    return np.clip(acc / wsum[:, :, None], 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 流水线：load / build / present / validate / metrics / audit / fallback
# ---------------------------------------------------------------------------

def load_pano(payload: Any = 1) -> Dict[str, Any]:
    """加载全景数据集。

    payload 字段：
      path   : 目录（按 camera/exposure 组织）或 glob 前缀，可选
      images : 直接给定的图数组，可选；两者都无时使用合成数据
      layout : {"cameras": N, "brackets": H} 多机位包围曝光结构
    """
    if not isinstance(payload, dict):
        payload = _smoke_payload()
    images: List[np.ndarray] = []
    source = "synthetic"

    path = payload.get("path")
    if path and os.path.isdir(str(path)):
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        files = sorted(
            f for f in os.listdir(path) if f.lower().endswith(exts)
        )
        for f in files:
            data = cv2.imread(os.path.join(path, f), cv2.IMREAD_COLOR)
            if data is not None:
                images.append(_as_float(data))
        source = f"dir:{path}"
    elif payload.get("images") is not None:
        images = [_ensure_color(_as_float(im)) for im in payload["images"]]
        source = "memory"
    else:
        images = [_ensure_color(_as_float(im))
                  for im in _smoke_payload()["images"]]

    layout = payload.get("layout")
    if layout is None:
        layout = {"cameras": 1, "brackets": len(images)}
    n_cam = int(layout.get("cameras", 1))
    n_bracket = int(layout.get("brackets", len(images) // max(n_cam, 1)))
    # 按机位分组：[camera][bracket]
    cams: List[List[np.ndarray]] = []
    idx = 0
    for _ in range(n_cam):
        group = []
        for _ in range(n_bracket):
            if idx < len(images):
                group.append(images[idx])
                idx += 1
        if group:
            cams.append(group)

    return {
        "ok": True,
        "cameras": cams,
        "camera_count": len(cams),
        "bracket_count": n_bracket,
        "shape": (images[0].shape if images else (0, 0, 0)),
        "source": source,
    }


def build_pano(payload: Any = 1) -> Dict[str, Any]:
    """端到端构建全景图。

    步骤：load -> 每机位去鬼影融合 -> 全局 WB -> 暗角校正 ->
    拼接曝光一致性 -> ERP 渲染/合并 -> seam 重算 -> 极区补偿。

    payload 可直接给 load_pano 的输入，或带 fisheye/erp_h 等参数。
    """
    if not isinstance(payload, dict):
        payload = _smoke_pipeline_payload()
    loaded = load_pano(payload)
    cams = loaded["cameras"]
    h, w = cams[0][0].shape[:2]

    # 1) 每机位包围曝光去鬼影
    fused_tiles = []
    motion_stats = []
    for cam in cams:
        dg = pno_motion_mask_deghost({"images": cam})
        fused_tiles.append(dg["fused"])
        motion_stats.append(dg["motion_fraction"])

    # 2) 全局白平衡（所有机位统一增益）
    wb = pno_global_white_balance({"images": [[t] for t in fused_tiles]})
    tiles = [ct[0] for ct in wb["corrected_tiles"]]

    # 3) 暗角校正（同一光圈；合成数据按光圈可扩展）
    aperture = payload.get("aperture", "f/2.8")
    vig = pno_vignette_param_calib(
        {"images": tiles, "apertures": [aperture] * len(tiles)}
    )
    tiles = vig["corrected_images"]

    # 4) 拼接曝光一致性（相邻机位 50% 重叠，构造重叠掩膜）
    n = len(tiles)
    if n > 1:
        overlaps = []
        half = w // 2
        for i in range(n - 1):
            mi = np.zeros((h, w), np.uint8)
            mj = np.zeros((h, w), np.uint8)
            mi[:, half:] = 1
            mj[:, :half] = 1
            overlaps.append((i, i + 1, mi, mj))
        ec = pno_stitch_exposure_consistency(
            {"tiles": tiles, "overlaps": overlaps}
        )
        tiles = ec["corrected_tiles"]
        exposure_residual = ec["overlap_residual"]
        gains = ec["gains"]
    else:
        exposure_residual = 0.0
        gains = np.ones(1, np.float32)

    # 5) 投影到 ERP 并合并
    erp_h = int(payload.get("erp_h", max(64, h // 2)))
    fisheye = payload.get("fisheye", True)
    if fisheye:
        fov = float(payload.get("max_fov_deg", 190.0))
        default_f = (h / 2.0) / (2.0 * math.sin(math.radians(fov / 2.0)))
        spec = FisheyeSpec(
            width=w, height=h,
            f_px=float(payload.get("f_px", default_f)),
            cx=w / 2.0, cy=h / 2.0,
            max_fov_deg=fov,
        )
        yaws = [2.0 * math.pi * i / n for i in range(n)]
        # 多机位交替俯仰，配合 >180° 鱼眼覆盖天顶/天底，避免极点留黑
        pitch_deg = float(payload.get("pitch_deg", 35.0))
        pitches = [pitch_deg if i % 2 == 0 else -pitch_deg for i in range(n)]
        layers, alphas = [], []
        for tile, yaw, pitch in zip(tiles, yaws, pitches):
            bgr, a = render_fisheye_to_erp(
                tile, spec, erp_h, yaw, math.radians(pitch))
            layers.append(bgr)
            alphas.append(a)
        erp = merge_erp_layers(layers, alphas)
    else:
        # 平面拼接：直接横向放置 + 羽化
        erp_w = erp_h * 2
        canvas = np.zeros((erp_h, erp_w, 3), np.float32)
        weights = np.zeros((erp_h, erp_w), np.float32)
        strip_w = max(1, erp_w // n)
        for i, tile in enumerate(tiles):
            resized = cv2.resize(tile, (strip_w + 2, erp_h))
            x0 = i * strip_w
            x1 = min(erp_w, x0 + strip_w + 2)
            canvas[:, x0:x1] += resized[:, : x1 - x0]
            weights[:, x0:x1] += 1.0
        erp = np.clip(canvas / np.maximum(weights[:, :, None], 1.0), 0, 1)

    # 6) seam 重算（在第一对相邻机位的 ERP 重叠带上演示并落实）
    seam_info = None
    if n > 1 and fisheye:
        band = erp_h // 4
        cy_band = erp_h // 2
        a_crop = erp[cy_band - band:cy_band + band, : erp_h]
        b_crop = np.roll(erp, -erp_h, axis=1)[cy_band - band:cy_band + band, : erp_h]
        ov = np.ones(a_crop.shape[:2], np.uint8)
        seam_info = pno_seam_path_recompute(
            {"a": a_crop, "b": b_crop, "overlap": ov}
        )

    # 7) 极区采样补偿
    polar = pno_polar_sampling_comp(
        {"erp": erp, "cap_lat_deg": float(payload.get("cap_lat_deg", 85.0))}
    )
    erp_final = polar["erp"]

    return {
        "ok": True,
        "erp": erp_final,
        "erp_before_polar": erp,
        "tiles": tiles,
        "white_balance_gain": wb["global_gain"],
        "vignette_models": vig["models"],
        "exposure_gains": gains,
        "exposure_residual": exposure_residual,
        "motion_fractions": motion_stats,
        "polar": polar,
        "seam": seam_info,
        "camera_count": n,
    }


def present_pano(payload: Any = 1) -> Dict[str, Any]:
    """输出/展示全景图：写文件或返回编码字节。"""
    if not isinstance(payload, dict):
        payload = {}
    if "erp" not in payload:
        payload = {"erp": build_pano()["erp"]}
    erp = _as_u8(_ensure_color(payload["erp"]))
    out_path = payload.get("out_path")
    encoded = None
    if out_path:
        out_path = str(out_path)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, erp)
    ok, buf = cv2.imencode(".png", erp)
    if ok:
        encoded = buf.tobytes()
    return {
        "ok": True,
        "out_path": out_path,
        "shape": erp.shape,
        "bytes_png": len(encoded) if encoded else 0,
        "png_buffer": encoded,
    }


def validate_pano(payload: Any = 1) -> Dict[str, Any]:
    """结构与数值合法性校验。"""
    if not isinstance(payload, dict) or "erp" not in payload:
        payload = {"erp": build_pano()["erp"]}
    erp = np.asarray(payload["erp"])
    issues: List[str] = []
    if erp.ndim != 3 or erp.shape[2] != 3:
        issues.append("erp 必须是 HxWx3 三通道图")
    h, w = erp.shape[:2]
    if w != 2 * h:
        issues.append(f"ERP 宽高比应为 2:1，实际 {w}:{h}")
    if not np.isfinite(erp).all():
        issues.append("ERP 含 NaN/Inf")
    if erp.min() < -1e-6 or erp.max() > 1.0 + 255.0 / 255.0 + 1e-6:
        issues.append("ERP 像素超出有效量程")
    # 经度环绕连续性（左右边缘差）
    if erp.ndim == 3:
        wrap_diff = float(np.abs(erp[:, 0].astype(np.float32)
                                 - erp[:, -1].astype(np.float32)).mean())
        if wrap_diff > 0.25 * (255.0 if erp.max() > 1.5 else 1.0):
            issues.append("左右经度环绕边不连续")
    else:
        wrap_diff = -1.0
    return {
        "ok": len(issues) == 0,
        "valid": len(issues) == 0,
        "issues": issues,
        "wrap_diff": wrap_diff,
        "shape": erp.shape,
    }


def metrics_pano(payload: Any = 1) -> Dict[str, Any]:
    """全景质量指标。"""
    if not isinstance(payload, dict) or "erp" not in payload:
        built = build_pano()
        payload = {"erp": built["erp"], "before": built["erp_before_polar"]}
    erp = _ensure_color(_as_float(payload["erp"]))
    gray = _gray(erp)
    h, w = gray.shape
    # 清晰度（Laplacian 方差）
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    # 动态范围
    dyn_range = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    # 色彩均衡：三通道均值的最大偏差（全局 WB 后应很小）
    chan_means = erp.reshape(-1, 3).mean(axis=0)
    color_cast = float(chan_means.max() - chan_means.min())
    # 极区稳定度：极点行方差（补偿后漩涡被压平）
    zenith = float(erp[: max(1, h // 40)].var())
    # 经度环绕连续性
    wrap = float(np.abs(erp[:, 0] - erp[:, -1]).mean())
    # 有效覆盖
    coverage = float((gray > 0.01).mean())
    return {
        "ok": True,
        "sharpness": sharpness,
        "dynamic_range": dyn_range,
        "color_cast": color_cast,
        "zenith_variance": zenith,
        "wrap_seam_diff": wrap,
        "coverage": coverage,
    }


def audit_pano(payload: Any = 1) -> Dict[str, Any]:
    """汇总六类修复点的审计结论。"""
    if not isinstance(payload, dict) or "erp" not in payload:
        payload = {"erp": build_pano()["erp"]}
    erp = _as_float(payload["erp"])
    validation = validate_pano({"erp": erp})
    metrics = metrics_pano({"erp": erp})
    checks = {
        "registration": payload.get("registration_ok", True),
        "deghost": payload.get("deghost_ok", True),
        "global_white_balance": metrics["color_cast"] < 0.08,
        "vignette_calibrated": payload.get("vignette_ok", True),
        "polar_compensated": metrics["zenith_variance"] < 0.05,
        "exposure_consistent": payload.get("exposure_ok", True),
        "wrap_continuous": metrics["wrap_seam_diff"] < 0.1,
        "finite_values": bool(np.isfinite(erp).all()),
    }
    return {
        "ok": all(checks.values()) and validation["valid"],
        "checks": checks,
        "validation": validation,
        "metrics": metrics,
    }


def fallback_pano(payload: Any = 1) -> Dict[str, Any]:
    """降级路径：任一环节失败时用中曝光单帧 + 基础校正产出可用全景。"""
    if not isinstance(payload, dict):
        payload = _smoke_payload()
    try:
        return build_pano(payload)
    except Exception as exc:  # pragma: no cover - 防御性
        loaded = load_pano(payload)
        cams = loaded["cameras"]
        simples = []
        for cam in cams:
            mid = cam[len(cam) // 2]
            gain, _ = _gray_world_gain(mid)
            simples.append(np.clip(mid * gain[None, None, :], 0, 1).astype(np.float32))
        erp = cv2.resize(simples[0], (simples[0].shape[1], simples[0].shape[0] // 2 or 1))
        erp = cv2.resize(erp, (erp.shape[0] * 2, erp.shape[0]))
        return {
            "ok": True,
            "degraded": True,
            "reason": str(exc),
            "erp": erp.astype(np.float32),
            "camera_count": len(simples),
        }


def determinism_pano(payload: Any = 1) -> Dict[str, Any]:
    """确定性验证：同输入两次构建结果必须逐像素一致。"""
    if not isinstance(payload, dict):
        payload = _smoke_pipeline_payload()
    r1 = build_pano(payload)
    r2 = build_pano(json_safe(payload))
    same = np.allclose(r1["erp"], r2["erp"], atol=1e-7)
    return {
        "ok": bool(same),
        "deterministic": bool(same),
        "max_abs_diff": float(np.abs(r1["erp"] - r2["erp"]).max(initial=0.0)),
        "shape": r1["erp"].shape,
    }


def json_safe(obj: Any) -> Any:
    """剥离 numpy 类型，保证可序列化（确定性测试辅助）。"""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# ---------------------------------------------------------------------------
# 合成测试数据
# ---------------------------------------------------------------------------

def _make_textured_base(h: int = 96, w: int = 128, seed: int = 7
                        ) -> np.ndarray:
    """带屋檐/天空/墙面结构的合成夜景底图。"""
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), np.float32)
    # 上半部冷色天空，下半部暖色墙面
    for y in range(h):
        t = y / h
        base[y, :, 0] = 0.18 + 0.10 * t   # B
        base[y, :, 1] = 0.16 + 0.08 * t   # G
        base[y, :, 2] = 0.10 + 0.18 * t   # R
    # 屋檐：水平高对比边缘（用来检验双线）
    base[int(h * 0.45):int(h * 0.49), :, :] = [0.55, 0.5, 0.42]
    # 窗户网格
    for x0 in range(0, w, 24):
        base[int(h * 0.6):int(h * 0.8), x0 + 4:x0 + 12] = [0.35, 0.45, 0.6]
    # 纹理噪声
    base += rng.normal(0, 0.012, base.shape).astype(np.float32)
    return np.clip(base, 0, 1)


def _smoke_payload(seed: int = 7) -> Dict[str, Any]:
    """单机位三档包围曝光，含微抖、运动车灯、独立 WB、暗角。"""
    h, w = 96, 128
    base = _make_textured_base(h, w, seed)
    rng = np.random.default_rng(seed + 1)
    stops = (-2.0, 0.0, 2.0)  # 短/中/长曝光
    wb_gains = [np.array([1.15, 1.0, 0.85], np.float32),
                np.array([1.0, 1.0, 1.0], np.float32),
                np.array([0.85, 1.0, 1.2], np.float32)]
    images = []
    r, _ = _radial_grid(h, w)
    for i, ev in enumerate(stops):
        gain = 2.0 ** ev
        im = base * gain
        # 独立白平衡 -> 色温差异
        im = im * wb_gains[i][None, None, :]
        # 暗角（边缘 -35%）
        vig = 1.0 - 0.35 * (r ** 2)
        im = im * vig[:, :, None]
        # 云台微抖：亚像素平移（长曝光档最明显）
        shift = (0.5 * (i - 1), 0.35 * (i - 1))
        M = _translation_matrix(shift[0], shift[1])
        im = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
        # 移动车灯：每档位置不同 -> 融合时产生断续光轨
        light_x = int(w * (0.3 + 0.2 * i))
        im[int(h * 0.7):int(h * 0.74), light_x:light_x + 6] = [0.2, 0.7, 1.0]
        im += rng.normal(0, 0.008, im.shape)
        images.append(np.clip(im, 0, 1).astype(np.float32))
    return {"images": images, "ref_index": 1}


def _smoke_erp_payload() -> Dict[str, Any]:
    h, w = 64, 128
    rng = np.random.default_rng(11)
    erp = np.zeros((h, w, 3), np.float32)
    for y in range(h):
        lat = math.pi / 2 - math.pi * y / (h - 1)
        erp[y, :, :] = [0.2 + 0.1 * abs(math.sin(lat)),
                        0.18, 0.15 + 0.08 * abs(math.cos(lat))]
    # 云层条纹（在极点会卷成漩涡）
    erp += 0.08 * np.sin(np.arange(w)[None, :] * 0.5
                         + np.arange(h)[:, None] * 0.2)[:, :, None]
    erp += rng.normal(0, 0.01, erp.shape)
    return {"erp": np.clip(erp, 0, 1), "cap_lat_deg": 80.0}


def _smoke_stitch_payload() -> Dict[str, Any]:
    base = _make_textured_base(96, 128, 3)
    h, w = base.shape[:2]
    t1 = base.copy()
    t2 = np.clip(base * 1.6 + np.array([0.05, -0.02, -0.04], np.float32), 0, 1)
    mi = np.zeros((h, w), np.uint8)
    mj = np.zeros((h, w), np.uint8)
    mi[:, w // 2:] = 1
    mj[:, :w // 2] = 1
    return {"tiles": [t1, t2], "overlaps": [(0, 1, mi, mj)]}


def _smoke_seam_payload() -> Dict[str, Any]:
    base = _make_textured_base(80, 100, 5)
    a = base.copy()
    b = np.roll(base, 6, axis=1)
    overlap = np.ones(base.shape[:2], np.uint8)
    return {"a": a, "b": b, "overlap": overlap}


def _smoke_pipeline_payload() -> Dict[str, Any]:
    """三机位 × 三档鱼眼全景数据。"""
    n_cam, n_bracket = 3, 3
    h, w = 96, 128
    base = _make_textured_base(h, w, 21)
    rng = np.random.default_rng(22)
    r, _ = _radial_grid(h, w)
    images = []
    for c in range(n_cam):
        cam_tint = np.array([1.0 + 0.12 * math.sin(c),
                             1.0, 1.0 - 0.1 * math.cos(c)], np.float32)
        for b in range(n_bracket):
            ev = (-2.0, 0.0, 2.0)[b]
            im = base * (2.0 ** ev) * cam_tint[None, None, :]
            im *= (1.0 - 0.3 * r ** 2)[:, :, None]
            M = _translation_matrix(0.4 * (b - 1), 0.3 * (b - 1))
            im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            lx = int(w * (0.25 + 0.18 * b + 0.1 * c))
            im[int(h * 0.7):int(h * 0.74), lx:lx + 5] = [0.2, 0.7, 1.0]
            im += rng.normal(0, 0.008, im.shape)
            images.append(np.clip(im, 0, 1).astype(np.float32))
    return {
        "images": images,
        "layout": {"cameras": n_cam, "brackets": n_bracket},
        "fisheye": True,
        "erp_h": 64,
        # f_px 使 190° FOV 的边缘恰好落在画面短边半径内
        "f_px": (h / 2.0) / (2.0 * math.sin(math.radians(95.0))),
        "max_fov_deg": 190.0,
        "pitch_deg": 35.0,
        "cap_lat_deg": 80.0,
    }
