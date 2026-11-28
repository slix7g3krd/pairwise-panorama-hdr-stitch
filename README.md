# pairwise-panorama-hdr-stitch

## 领域

游戏、图形与多媒体

## 主题

全景包围曝光拼接与极区采样

## 说明

曝光对齐配准、运动掩膜去鬼影、全局白平衡。

初始状态下 `imaging/pano.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
