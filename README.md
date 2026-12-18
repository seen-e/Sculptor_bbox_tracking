# Sculptor Bbox Tracking

动作切分 → 释放帧 Bbox 标注 → 视频双向追踪。三个阶段在一个 Python 包中运行，共用 episode 清单、配置和结果目录，支持分阶段重跑与断点复用。

本次整合来源为 1018 实例 `sculptor_experience` 的代码快照（2026-12-17）；模型权重、原始数据、历史输出和 API 密钥不入库。当前分支为 `dev_xcc`。原服务器框架和任务不会被本地整合修改。

## 模块

```text
src/sculptor/
  action_segmentation/   压力/吸盘信号动作切分、吸附细分算法
  release_bbox/          VLM选帧、SAM候选分割、VLM审核/重选帧
  video_tracking/        SAM3/SAM3.1双向实例追踪、可选接近阶段续追
  pipeline/              统一输入校验、配置、阶段调度与结果衔接
configs/                 可复制的配置模板
inputs/                  episode清单模板
tests/                   模块回归与阶段衔接测试
docs/                    输入输出约定、迁移差异和来源清单
```

## 安装与运行

CPU 调度环境使用 Python 3.10+，并安装 FFmpeg；SAM 推理环境另外安装对应 SAM 源码、CUDA PyTorch 和权重。SAM 源码兼容性以原实例的 `sculptor_sam_tracking/vendor/sam3` 为准，配置 `runtime.sam_source` 指向该源码根目录，不能只依赖失效的 editable 安装记录。

```bash
pip install -e '.[test]'
cp configs/pipeline.example.json configs/pipeline.local.json
# 编辑配置路径，以及 inputs/episodes.example.json 的实际数据。
export SCULPTOR_VLM_API_KEY_0Z34='实际密钥'

# 只检查输入范围，不加载模型、不调用API、不写结果
sculptor --config configs/pipeline.local.json --dry-run

# 依次执行三个阶段
sculptor --config configs/pipeline.local.json

# 单独执行或重跑某个阶段
sculptor --config configs/pipeline.local.json --stage segmentation
sculptor --config configs/pipeline.local.json --stage release-bbox
sculptor --config configs/pipeline.local.json --stage tracking

python -m pytest -q
```

也可用 `python -m sculptor` 替代 `sculptor`。路径相对其所属配置/清单文件解析；`*.local.json` 和输出目录已加入 `.gitignore`。Windows 可做开发、配置检查和 CPU 测试，实际 GPU 任务在配置的 Linux/CUDA 环境执行。

## 默认行为

- **动作切分**：默认 `existing`，导入已经审核的动作结果，保证现有阶段边界不被恢复代码改动。新数据可改为 `signals`，输入轻量 `frame_index/timestamp/fluid_pressure/suction_on`。目前恢复的信号算法会输出四阶段及 `unknown`，**不等同于历史强制双平台 v7/v8 策略**；详见迁移说明。
- **释放 Bbox**：5 FPS，释放后延长 1.6 秒；VLM 选帧后，SAM 分割候选，再由 VLM 确定目标。focus 使用确认过的传送带参考01/02；其他视角仍走当前画面传送带候选模式。无合适候选可重选帧，最多3次；无法确认则待审核，不强行填框。不使用前次轨迹规则筛选实验。
- **视频追踪**：默认 **SAM3**，10 FPS，额外包含整数秒及边界帧。默认 `interval_mode=release_context`：追踪完整周期，从前次释放结束（首次从片头）到本次释放标注记录的扩展终点，默认释放结束后1.6秒，并截到视频末尾。提示帧将此固定区间拆成倒放和正放两部分；选帧早晚不改变整体范围。框缺失保存 `null`，不做卡尔曼补框。可选接近阶段续追默认开启，仅在已追进接近但未覆盖完整接近时触发。
- **模型分别配置**：候选箱子批分割沿用已验证的SAM3.1批处理接口；视频追踪默认使用SAM3权重。两者不是同一项设置，代码不会把SAM3权重交给SAM3.1构造器。
- **并发**：VLM按episode并发；候选分割动态拼batch（96为上限，不保证每批填满）；追踪用独立模型进程平均分配episode，模型内部并发处理片段，会话之间共享推理锁。一个episode抽帧缓存复用，完成后清理。

## 输出

```text
output_root/
  action_segmentation/<dataset>/episode_000000.json
  release_bbox/<dataset>/episode_000000/release_000/result.json
  video_tracking/<dataset>/episode_000000/release_000/box_1/result.json
  run/       冻结清单、运行配置和阶段状态
  logs/      推理日志
  cache/     临时缓存
```

每个目标独立追踪，保留原始帧号、episode时间、种子框来源、双方向结果及是否续追。时间区间为左闭右开，坐标是原图左上角起点的像素 `xyxy`，右下边界为exclusive。有框率表示输出覆盖，不代表准确率或人工审核通过。

详细接口见 [输入输出](docs/contracts.md)，版本边界见 [迁移说明](docs/migration.md)。
