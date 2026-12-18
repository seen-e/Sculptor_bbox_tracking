# focus传送带图像参考

2026-12-16：从8个数据集各抽3张释放结束扩展范围内的帧，共24张，使用SAM3.1、文本roller conveyor、batch_size=24批量分割。整批37.36秒。分割阈值保持原配置0.0，未修改正式标注阈值。

检查原图与候选掩膜后，选入4张清晰参考，覆盖传送带位于画面左侧、右侧、画面下部及带有货箱的情况。未把误分到机械臂的候选加入参考库。参考掩膜是SAM可见区域示例，不是传送带全边界精确人工标注。

每个ref目录保存original.png、mask.png、overlay.png、reference.png。reference.png左边原图，右边青色标出传送带可见承载面。manifest.json保存来源、帧号、episode时间、候选ID、分数和图像校验值。

## 接入方式
release_bbox_v3按sample.camera自动绑定：仅observation.images.cam0_focus默认启用。初次选帧、空间过滤、最终选框、重新选帧请求前加入用户确认的01、02两张参考图。参考之后的原有图像顺序不变。提示词明确参考来自其他片段，不提供当前目标身份、坐标或候选ID，不能照搬位置；上方指真实空间关系。

保留当前帧的SAM传送带分割和空间审核；参考仅帮助模型识别传送带。需要关闭时配置conveyor_references.enabled=false；max_images可设1至4；manifest可指定其他参考库。清单的camera必须匹配。图像校验值纳入运行配置签名，参考变更后不会错误复用旧缓存。

代码：box_bbox/agent/conveyor_references.py；接入box_bbox/agent/client.py和box_bbox/release_flow/workflow.py。修改前代码备份在experiments/focus_conveyor_references_20261216/code_before_references。

验证：27项测试通过，覆盖实际请求组装、图像顺序、缓存、不同camera隔离、显式关闭、文件完整性和既有流程。尚未重跑100条VLM效果对比。全量focus标注任务仍暂停，旧标注未覆盖。

用户最终确认：只启用conveyor_ref_01与conveyor_ref_02；03、04保留为未启用候选，不输入模型。
