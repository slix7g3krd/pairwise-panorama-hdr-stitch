# pairwise-panorama-hdr-stitch

## 领域

游戏、图形与多媒体

## 主题

全景包围曝光拼接与极区采样

## 说明

六个修复点及对应实现（`imaging/pano.py`，仅依赖 numpy + OpenCV）：

| 失效现象 | 入口函数 | 修复方法 |
| --- | --- | --- |
| 长曝光云台微抖、半像素视差导致屋檐双线 | `pno_exposure_align_register` | 中位数辐射增益归一化 → 相位相关平移初值 → ECC 亚像素仿射精修，失败回退单位阵 |
| 移动车灯留下断续光轨 | `pno_motion_mask_deghost` | 配准后鲁棒残差运动掩膜（形态学+连通域），静态像素曝光/清晰度加权融合，运动像素回退中曝光参考帧，距离变换羽化 |
| seam 两侧白平衡独立、色温跳变 | `pno_global_white_balance` | 先建全局灰目标，再让各机位以独立增益映射到同一灰目标 |
| 固定多项式暗角、换光圈边缘反转/同心环 | `pno_vignette_param_calib` | 按光圈分组 Huber 稳健拟合偶次多项式，校正因子限幅防过冲 |
| 85° 以上采样不足、天顶漩涡 | `pno_polar_sampling_comp` | 南北极立体角（保角）重采样 + 随余纬反比增强的方位向抗混叠模糊，3° 软过渡回贴 |
| 拼接曝光不一致 | `pno_stitch_exposure_consistency` | 重叠对 Huber 最小二乘拟合斜率，图最小二乘求全局对数增益，锚定参考曝光水平 |

另含 `pno_seam_path_recompute`（梯度最小 seam 动态规划 + 羽化）与
`load/build/present/validate/metrics/audit/fallback/determinism` 完整流水线，
鱼眼等立体角投影、多机位俯仰覆盖全球面。

所有公开入口在传入整数（如 `1`）或 `None` 时执行内置合成自检并返回非空结果。

运行测试：

```bash
python -m pytest -q
```

- `tests/test_pano.py`：契约冒烟测试（每个入口返回非 None）
- `tests/test_quality.py`：带已知真值的算法质量回归（共 30 个测试）

