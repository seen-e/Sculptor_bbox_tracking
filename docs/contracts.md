# 三阶段输入输出约定

## Episode清单

顶层 `tasks` 为episode数组，必须包含 `dataset_id`、`episode_index`、`frames`、`fps`、`camera`、`video_path`。`video_start_seconds` 指该episode在视频分块文件中的起点，默认0；算法内部帧号始终从该episode的0开始。不同视角应使用不同的output_root，避免混合结果。

动作阶段输入二选一：

- `annotation_path`：已有动作结果JSON；也可统一通过 `segmentation.existing_root/<dataset>/episode_NNNNNN.json` 定位。
- `signals_json` 或 `signal_files`：轻量JSON列数组或Parquet文件。仅包含一个episode；必须有完整且不重复的 `frame_index` 和 `timestamp/fluid_pressure/suction_on`。帧号可乱序，加载时排序，但不能缺帧。`segmentation.release_value` 显式指定0或1代表释放，默认0，调用前应确认数据规范。

如需只处理指定释放段，清单可包含 `selected_release_indices: [0, 2]`。释放编号对应动作区间里按时间排序的release段，从0开始。

## 动作结果

`segments` 每项含 `phase/start_frame/end_frame/start_time/end_time`。时间按episode帧号和FPS统一计算。支持 approach、adsorption、transport、release，以及历史 grasp_transport、robot_return、unknown。不允许重叠或超出episode。允许没有释放段，该episode跳过后续检测。

## 释放帧结果

`sample` 保留动作文件哈希、相机、释放区间和扩展的采样上下文。`selected_frame_index` 可位于释放后1.6秒的实际采样范围内，追踪入口明确支持该情况。`targets` 每项保存独立 `target_id/bbox_xyxy`；需要人工审核的结果不会作为自动追踪种子，默认只接受 `model_accepted`。

VLM看到的是当前片段的帧序列及候选图；focus额外附加外观参考图。参考图不提供当前目标身份或几何坐标。

## 追踪结果

每个release下每个目标单独保存。`directions.earlier_reverse` 是提示帧往早期的倒序传播；`later_forward` 是往后传播；`frames` 是去重合并后的时间正序结果。

默认 `tracking.interval_mode=release_context`。固定追踪区间为 `[上一次release.end_frame（首次为0）, sample.context_end_frame)`，正放最后一帧为 `context_end_frame-1`。直接读取释放Bbox结果中记录的实际扩展终点，不在提示帧后再次累加1.6秒；提示帧位于扩展区域也使用相同区间。没有上下文元数据的旧结果仅追到本次release结束，不猜测延长时长。`seed` 中记录 `interval_mode/cycle_start_frame/context_end_frame` 供核对。

历史种子相对区间仅在显式设置 `interval_mode=seed_window` 时使用，此时需同时提供 `previous_release_offset_seconds` 和 `after_seed_seconds`。默认完整周期模式不使用这两个参数。区间或代码变更会使旧追踪签名失效，需要重新执行追踪阶段；已有合格释放框可继续复用。

帧记录有 `frame_index/episode_seconds/bbox_xyxy/status`；无预测时bbox为null。训练读取端应先判断该帧是否存在及bbox是否非空，不应默认每个整数秒必有框。`approach_retry` 记录可选续追是否触发、原因及来源。

已完成结果根据配置、代码、输入信息检查后复用；源动作或提示框发生变化会使对应追踪失效。阶段错误写入 `run/status.json` 并抛出异常；不可定位目标属于待审核状态，与程序执行错误区分。
