# 帝鸿第三阶段：原生参数片小形状闭环

日期：2026-12-03。状态：**PASS（仅限契约、拒绝路径和确定性小形状计算）**。

本阶段开始把“经验库／知识库原规则”落实为独立原生路径 `src/dihong/native`。旧 `src/dihong/experts.py`、`knowledge.py` 和会议数值 MVP 保留为历史机制对照，没有被当作新模型本体，也没有被新路径导入。

## 1. 本轮实际完成

- 专家片以裸 FFN 参数、直连知识轴和形状描述存在；计算由同一个 `NativeMoeEngine` 和通用算子完成，没有逐专家 `run()` 行为类。
- 专家实际参数量上限为 `4,000,000`，知识条目实际上限为 `1,000,000`；二者都允许更小，不按上限预分配。
- 知识条目数据字段严格为 `address / what / parameters`，不在条目中保存版本历史、热度、引用次数、装载位或运行日志。
- 知识叶子采用界／门／纲／目／科／属／种七级地址；父节点必须已有“是什么”的内容，叶子入库必须通过四项语义准入声明。
- `BindingTable` 实现专家—知识 1:N、跨分支和父节点整段绑定；同一知识参数对象可被不同专家共享，绑定不存在时明确报错。
- `ExpertHierarchy` 实现全局唯一名称、七层树、逐层候选池下推和显式复制生长入口；路由不会自动复制专家。
- 实现 top-k、调用方可提供的路由噪声、全链一次 softmax、裸 FFN、加权位移和残差加回。
- 公开入口 `python -m dihong.native.demo` 已真实执行并落盘，独立复核器已通过 14 项 artifact 检查。

## 2. 原规则到代码与测试的映射

| 原规则 | 当前入口 | 已有证明 | 边界 |
|---|---|---|---|
| 专家是裸 FFN 参数片，产出位移 | `specs.ExpertSlice`、`engine.ffn_displacement` | 通用 SiLU／矩阵乘法数值测试；专家无 `run` | 当前仅为小型 Python 数值算子 |
| 专家片不超过 4M，允许更小 | `check_parameter_limit`、`ExpertSlice` | 等于上限、低于上限、超过上限三类判据 | 未分配真实 4M 大张量 |
| 直连知识轴与分层打分 | `direct_axes`、`NativeMoeEngine.forward` | 候选池下推、噪声翻转选择 | 轴聚合方式未由原规则确定；`mean_axes` 只是显式测试聚合器 |
| 每层 top-k，全链一次归一 | `NativeMoeEngine.forward` | 八专家全局权重和为 1 | 学习噪声和门控参数尚未训练 |
| 加权和并残差加回 | `NativeMoeEngine.forward` | 独立预期 `[1.075, -0.95]` | 当前循环是顺序执行，只证明数学路径可并行化，不证明真实并行性能 |
| 专家—知识 1:N、全图可访问 | `KnowledgeLibrary.graph`、`BindingTable` | 父节点绑定到两条叶子、跨专家共享同一对象 | 倾向学习和绑定生长尚未实现 |
| 知识按完整语义条目组织 | `KnowledgeAddress`、`KnowledgeEntry` | 非七级叶子、缺父节点、缺任一语义准入均被拒 | “语义是否完整”仍需训练／评审流程提供真实判断，代码不能自行证明语义正确 |
| 一条知识只含地址、是什么、参数 | `KnowledgeEntry` | dataclass 字段全等检查 | 外部训练追溯表和运行事件内存尚待接入 |
| 知识唯一、路径唯一、显式取代 | `KnowledgeLibrary.add/replace` | 重复新增拒绝、同路径显式替换生效 | 删除后的地址永不复用需要训练侧持久台账，本轮未实现 |
| 专家复制生长 | `ExpertHierarchy.copy_child` | 显式复制不改原片、不超七层 | 会外验证、回滚和权限边界尚未接入；不能把它宣称为完整生长管线 |
| 知识库先预训练、经验库后训练 | 尚无训练入口 | 无 | 明确列为未实现，不用演示参数冒充训练结果 |
| 宏观会议调用微观 MoE | 当前只有原生微观路径 | 无 | 与会议议程、留座、共享池生命周期的原生适配是下一步 |

## 3. 当前可执行数学路径

通用裸 FFN：

```text
f_i(x) = down_i(SiLU(gate_i(x)) ⊙ up_i(x))
```

本轮为了验证“知识参数确实进入前向”，采用明确命名的 `additive_v0` 实验合成算子：

```text
d_i = f_i(x) + Σ knowledge_vector_ij
p   = softmax(所有已选专家的路由分)
y   = x + Σ p_i d_i
```

**原规则没有指定知识向量的唯一合成公式。** 因此 `additive_v0` 是可替换的实验选择，不能写成既有规则原文。正式训练前需要冻结知识合成接口及其验收任务。

## 4. 实际演示结果

- 输入：`[1.0, -1.0]`。
- 七层路径：`L1 → L2 → L3 → L4 → L5 → L6 → {L7A, L7B}`。
- 共选中 8 个专家片；每片实际 14 个参数（12 个 FFN 参数＋2 个直连轴参数），不是每片 4M。
- 两条知识各含 2 个演示参数；两条都真实改变了输出。
- 所有路由分为 0，全局权重均为 `1/8`。
- 输出：`[1.075, -0.95]`；移除知识调用后为 `[1.0, -1.0]`。
- artifact：`artifacts/native_demo/result.json`；独立复核：`artifacts/native_demo/verification.json`。

这些数字只证明当前手工参数的计算正确性。它们不是预训练结果、后训练结果、真实内存占用、吞吐、延迟或精度提升证据。

## 5. 复现

```powershell
Set-Location 'E:\DoubaoWork\projects\dihong'
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -p 'test_native.py' -v
python -m dihong.native.demo --output artifacts\native_demo
python tests\verify_native_artifact.py artifacts\native_demo
```

## 6. 明确未完成

- 真实参数文件的二进制格式、长期存储、完整性校验和按需装载。
- 原生共享池的认领、TTL、清退、复会与会议议程适配。
- 大张量后端、实际并行执行、真实内存／显存账和性能对照。
- 梯度回传、知识预训练、专家后训练、绑定倾向学习和会外复制／验证／回滚管线。
- 知识删除地址的永久停用台账，以及共同父节点、非功能分类等语义审计的持久证明。

下一阶段应先接通“原生参数片＋会议／共享池生命周期”，再冻结训练接口；没有明确授权时不启动真实训练或重负载推理。
