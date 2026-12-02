# 2026-11-03

## host_action 磁盘清理（约释放 5.3 GiB，39G → 34G）

执行用户确认的两项：

1. UR Fall 解压副本 `data/external/urfall/extracted/`（100 序列、14,932 PNG、5.4 GiB）已删除，保留官方 100 个 ZIP（5.3 GiB）。
   - 删除前：100/100 个 ZIP 逐个 `unzip -t` 通过；且用 `adl-01` 重建后 `diff -r` 与现存副本逐字节一致。
   - 新增恢复脚本 `data/external/urfall/restore_extracted.py`：不联网，先校验 ZIP SHA256（对照 `extraction_manifest.json`）再解压，支持 `--only`、`--dest`、`--force`；已验证 `adl-01` 与 `fall-01`（cam0+cam1）均可重建。
   - 影响面：`data/prepared/` 与各 manifest 已固化帧数据，训练/推理不受影响；只有重新准备数据前需要先还原。
2. 清理 `__pycache__`（排除 `.venv-imagegen`）、`.cache/ultralytics`、`data/runs/**/smoke_*`、`tool_smoke/`、`data/prepared/.../smoke_crops/`、`expansion_20261018/smoke_manifest.json` 与 `smoke_preview.jpg`，合计 1.9 MiB。

## 关键教训

- **`smoke_*` 不能盲删**：`data/external/hmdb51/official_splits/**/smoke_test_split*.txt` 是 HMDB51 官方“smoke（抽烟）”类别的划分文件，属于原始数据。
- **本机 rm/shutil 被 safe-delete 层接管**，默认全部移入 `~/.local/share/Trash`，`df` 不会变化；回收站内再次删除还会生成 `xxx.2` 嵌套条目。要真正释放空间必须显式 `CODEBUDDY_SAFE_DELETE_ENABLED=0`（或在回收站里清空）。
- 清理前先 `du` 量化、确认无训练进程、验证副本可重建，再动手；文档同步写进 `data/external/README.md` 的“清理记录”和主 README 的 UR Fall 条目。
