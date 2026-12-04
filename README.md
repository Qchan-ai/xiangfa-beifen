# 帝鸿：原生经验—知识模型本体与可恢复会议

版本：`0.7.0`。当前公开入口是 **`dihong.DihongModel`**，实现位于 `src/dihong/core/model.py`。

帝鸿在当前工程里的本体是：**原生运行机制＋经验参数片＋共享知识参数片**。本地已有模型只作为离线切分、导入参数的来源；运行时不外接模型，也没有外部 LLM API、网络客户端或模型服务依赖。

> 当前交付是**真实可运行的小形状原生机制**，不是训练完成的通用大模型。训练、回放与晋升管线已经实现，但本轮只计算梯度并验证合同，没有执行训练。

## 当前已实现

### 1. 经验＋共享知识的组合专家

- `composition.py`：自然结构参数片、shape/dtype/来源、整行切分与精确重组、纯参数 JSON 离线导入。
- `weight_import.py`：真实 Safetensors 文件头、张量边界与重叠校验，BF16／FP16／FP32／FP8 等参数解码，完整向量与完整行区间有界导入；来源记录包含 header 与所选 payload 的 SHA-256，不构造来源模型。
- 百科式知识条目包含标题、摘要、完整参数片、适用域、语义关系、版本和内容哈希；命中与驻留日志不写入条目。
- `CompositeExpert` 使用统一 `affine_shared_v1` 算子，经验矩阵、偏置和知识门控真实进入前向。
- 多个组合专家引用同一个知识对象，分别记录经验参数量、引用知识量、去重驻留量和有效可寻址参数量。
- 4M／1M 是自然结构优先的软上限：允许更小，尽量不超；完整结构超限时必须有例外说明，不能机械硬切。

### 2. 参数化原生规划与会外学习管线

- `planner.py`：`NativePlannerModel` 由帝鸿自身经验参数做 softmax 前向，规划知识可改变动作分布。
- 动作包括保留、删除零效应节点、更新知识引用、增加深度和追加校验；提案仍须通过原质量门才能晋升。
- `AgendaCardLibrary / NameGate / NativeHost` 支持点名复用、无匹配现拆和未点名不读。
- `training.py`：规划器交叉熵梯度、冻结知识参数的经验训练梯度、离线更新函数、版本晋升、轨迹回放和重新验证回滚。
- 当前规划器参数是测试初始化值；hash／数值特征只用于机制验证，不代表文本或多模态语义理解能力。

### 3. 通用算子与可恢复长会

- `general_operators.py`：动态 `depth`、`weighted_residual / replace / append / candidate_only`、`call / sample / token`、事件／步进／rollout／流式时钟、容量入口、安全比较条件和可重放随机种子。
- `runtime.py`：会中追加议程、外部等待与回执复会、只执行 pending、负向级联重验、LCP 增量失效和分段流式输出。
- trace 只有“已封版且跨段引用为零”才释放；未封版或仍被引用的段保留。
- 会议 checkpoint 保存节点、输出、知识版本、pending、回执、trace 和执行次数，带 SHA-256、原子替换和回读；恢复后不重放已完成节点。
- `OwnershipLedger` 用 old owner、new owner、basis、expected version 换班；旧所有者或旧版本失败时不改现任记录。

### 4. 共享池、多会与资源账

- `pool.py`：按 `(entry_id, version)` 跨会共享，同一对象只装载一次；支持预取、换版失效、清退后重叫和自适应保留分数。
- 引用计数与主认领分离；嵌套引用最后一次释放才摘引用，主认领提高保留优先级但不是永久免清退。
- 驻留档为 `meeting / agenda / immediate`；外部等待让出计算态但保留现场，换出必须有恢复引用和已封版 trace。
- `resources.py`：多会计算槽、驻留参数上限、风险／到达顺序排队、全局峰值；排队会议不提前占驻留预算。
- `ResourceLedger` 实测 Python 墙钟、CPU 和分配账，并输出 P50/P95/P99；GPU／显存没有探针时保持 `null`，不填零冒充实测。

### 5. 手册治理与持久化

- 手册候选必须经过全部任务、知识版本和内容签名验证；质量下降拒绝，回滚也重新验证。
- 在线参数权限按 `online_mutable` 白名单执行；既有节点和新增节点都不能偷带经验或知识权重。
- `PersistentManualRegistry` 使用 OS 文件锁、原子替换、签名校验和回读；独立进程可读写同一注册表，过期父版本不能覆盖新晋升。

### 6. 本地模型供体、通用模型算子与经验能力层

- `model_primitives.py` 提供 17 个无第三方依赖的小形状原语：linear、embedding、RMSNorm／LayerNorm、softmax、GELU、SwiGLU、RoPE、attention、conv2d、上采样、diffusion step、categorical、state transition、CTC greedy、NMS、cosine rank。
- 所有原语进入同一个 `NativeOperatorExecutor`；没有逐专家静态模型对象。知识激活若未声明组合规则会被拒绝，不能假报参与计算。
- `capabilities.py` 初始定义 20 个经验能力层，覆盖语言、多模态、文档、图像／视频、ASR／TTS、音乐、3D、感知、修复、可控生成、世界状态、策略价值、排序和 Agent 规划；没有固定层数上限。
- 每层分别记录参数供体、算子、语义适配、经验训练和真实验收。当前 20 层所需原语均存在，但 `native_task_ready` 仍须五项同时成立。
- `scripts/import_local_parameters.py` 已读取 6 个真实 Safetensors 供体，并记录 7 个其他格式供体；真实导入 Qwen3-VL 的 2 个完整小张量，共 2176 个参数。

## 实际验收

- **全仓轻量回归：114/114 通过**。
- 其中**当前机制 84 项**；`test_native / test_prototype / test_benchmark` 共 30 项只作历史实验与兼容检查，不计入当前架构完成度。
- 正式统一入口：`artifacts/full_demo/result.json`。
- 独立复核：`artifacts/full_demo/verification.json`，**16/16 通过**；7 类篡改均被检出。
- 统一 artifact 含 4 个真实轻量资源样本；未执行训练，未构造来源模型，未启动推理服务。
- 本地参数入口：`artifacts/local_model_import/summary.json`，8 项复核全部通过；20 层原语就绪、16 层有本地供体、完整任务就绪 0。
- 逐项问题、根因、修正与判据见 [VERIFICATION.md](VERIFICATION.md)。

## 仍未完成或不能据此宣称

1. 没有执行预训练、后训练或经验片训练；没有训练后的规划器质量结论。
2. 已真实读取 Safetensors 并导入小张量；PTH／CKPT／ONNX／GGUF 目前只盘点文件，尚无对应张量读取器。完整层／整模前后等价、反量化误差和全量重组尚未验收。
3. 没有真实语言、视觉、音频、视频、世界模型任务的通用质量或泛化结论；17 个原语不是完整模型流水线。
4. `valid_when` 当前是白名单路径比较，不是任意表达式语言；通用算子只覆盖文档列出的显式枚举与小形状语义。
5. 多会与共享池是小形状状态机；没有真实 GPU、KV、分布式存储或生产负载性能结论。
6. 知识条目语义分类树、超限例外的长期预算、真实教材与验收任务集仍需后续冻结。

## 目录

```text
src/dihong/core/model.py               DihongModel 原生组合入口
src/dihong/core/composition.py         参数片、百科知识、经验片、组合专家
src/dihong/core/weight_import.py       Safetensors 有界读取、自然切片与来源哈希
src/dihong/core/model_primitives.py    17 个跨模型族小形状原语
src/dihong/core/capabilities.py        无固定上限的经验能力层与就绪状态
src/dihong/core/planner.py             参数化规划器、议程卡、名目门控
src/dihong/core/training.py            离线梯度、训练、回放、版本晋升
src/dihong/core/general_operators.py   通用数据驱动算子
src/dihong/core/runtime.py             长会、恢复、流式、世界状态、所有权
src/dihong/core/pool.py                共享知识池、引用、认领与清退
src/dihong/core/resources.py           多会配额与实测资源账
src/dihong/core/persistence.py         跨进程手册注册表
src/dihong/core/full_demo.py           统一公开 artifact 与独立复核
src/dihong/core/manual.py              动态手册与在线参数边界
src/dihong/core/meeting.py             核心短会、质量门与唯一写者
src/dihong/native/                     历史小形状 MoE 实验
tests/                               现行测试、历史兼容与独立复核
```

## 运行

需要 Python 3.11+；运行时零第三方依赖，不使用 numpy。

```powershell
Set-Location 'E:\DoubaoWork\projects\dihong'
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -p 'test_*.py' -v
python -m dihong.core.full_demo
python scripts\import_local_parameters.py
python scripts\package_full_release.py
```

旧阶段复现方法与边界保留在 `PHASE3_NATIVE.md`、`PHASE2_BASELINE.md`、`CORE_SHORT_MEETING.md`、`DYNAMIC_MANUAL.md`。旧固定七层、固定 TTL、旧池规则和历史测试数量均不是当前全局定律。

## 原设计资料

53 个原设计文件已按原目录结构迁移到：

`E:\AI\Chat\工作区\archive\2026-12-03_帝鸿设计资料_实现前\`

迁移前后逐文件 SHA-256 一致；恢复方法见该目录的 `恢复说明.md`。
