# 2026-12-17 整合说明

代码取自1018实例的三个现有框架，只复制Python代码、模块测试及focus参考图，没有模型、原始视频、信号数据、实验产物、密钥或第三方SAM源码。原文件哈希见 `source_snapshot.json`。

包名映射：`subtask_annotation → sculptor.action_segmentation`、`box_bbox → sculptor.release_bbox`、`tracking → sculptor.video_tracking`。正式入口统一为 `sculptor`；原模块内部的历史实验入口不作为统一流程使用。

此次处理的衔接问题：

1. 统一清单及结果根目录，移除候选GPU进程对旧兄弟框架路径的依赖。
2. SAM3与SAM3.1视频模型显式选择，SAM3严格加载对应权重。
3. 追踪种子允许来自释放后扩展的实际采样区间，仍校验相机和动作哈希。
4. 将release区间直接传给可选接近续追，避免扩展种子不在release区间时无法定位动作周期。
5. 每episode一次解码请求帧，并供多个目标、正反向和接近续追复用；临时缓存路径不计入续跑签名。

## 动作切分历史差异

当前恢复的 `segmentation/engine.py` 是基于稳定平台和压力阈值的四阶段算法；旧测试目录里另有期待强制双平台、合并grasp_transport、片尾归位的历史测试，与当前恢复源码不匹配。它们不是这次整合后的行为承诺，也没有冒充“全部通过”的回归测试。本仓库默认导入已有审核动作结果；signals模式明确标记 `restored_signal_v1`，可能出现unknown。

`refine_adsorption.py` 保留历史合并阶段内部再次切分的能力，但本次没有自动修改已有审核边界。若要完全复现历史v8生产切分，需找到对应版本代码并针对原信号做回归，而不能只凭旧README重跑。

## 不在本次整合范围

completion、review、xuxin等缺框修复和实验框架没有复制到主流程。全量生产数据未重跑、未迁移；原实例上的独立SAM3测试继续运行。配置中的路径是模板，部署前须替换。现有原生模块的实验CLI默认值不代表已部署任务配置。
