# 帝鸿当前统合核心：计算包、质量门与单场短会

日期：2026-12-03。状态：**小形状机制闭环已通过；不是训练完成的帝鸿模型。**

## 1. 这一阶段做了什么

新增 `src/dihong/core`，按当前统合讨论而不是旧待定稿实现：

1. 计算包显式携带输入／输出、合成位置、路由权重、依赖、知识版本、写向、深度、质量和失败语义。
2. 通用 `PackageExecutor` 分流执行：神经 `affine_delta` 返回 delta 与 residual state；结构化 `threshold_conclusion` 只返回 conclusion，不生成伪位移。
3. `KnowledgeCatalog` 把版本、适用域和参数载荷一起校验；新版必须声明 `supersedes`，旧版不能继续激活。
4. 每项质量门输出 `gate_what / checked_n / passed / details`；`checked_n=0` 必失败，任务 oracle 能拒绝“非空且有限但答错”的结果。
5. 短会只按依赖图决定顺序，节点声明顺序可以颠倒；没有 check→classify→audit 式全局固定管道。
6. 知识换版后，直接使用节点及全部下游进入 `needs_recheck`；不会静默沿用旧命中。
7. 最终写入同时校验唯一写者和 `base_version`。可选 JSON 持久化采用临时文件、`os.replace` 原子替换和写后回读；校验失败不修改正式文件。
8. 包实际参数上限 4M、知识条目实际参数上限 1M；只按实际数量检查，不补零、不占满。

## 2. 真实公开用例

入口：

```powershell
Set-Location 'E:\DoubaoWork\projects\dihong'
$env:PYTHONPATH = "$PWD\src"
python -m dihong.core.demo
```

默认写入 `artifacts/core_demo/result.json`。本次已实际运行：

- 议程：`delta → conclusion`；结论依赖神经包的 residual state。
- 输入：`vector=[1.0, -1.0]`，零仿射权重、零偏置，知识 `affine.bias@v1=[0.5, -0.25]`。
- 神经输出：`delta=[0.5, -0.25]`，`state=[1.5, -1.25]`。
- 结构化输出：`{"label":"high","score":1.5}`。
- 最终 conclusion 继承上游 `affine.bias/v1` evidence，知识调用可回查到版本和 step。
- 随后注册 `affine.bias@v2` 取代 v1，`delta` 与 `conclusion` 均进入 `needs_recheck`。

这证明的是参数、依赖、知识版本、质量和失效路径真实连通，不证明该阈值分类器具有通用智能。

## 3. 验证结果

| 项目 | 结果 | 证据 |
|---|---:|---|
| 核心小形状机制测试 | 12/12 通过；只覆盖本报告列出的机制 | `artifacts/core_final_tests.txt` |
| 旧代码兼容检查（非现行架构验收） | 42/42 通过，含旧 30 项历史断言 | `artifacts/core_full_regression.txt` |
| 公开 demo | PASS | `artifacts/core_demo_run.txt` |
| 独立 artifact 复核 | 11/11 PASS | `artifacts/core_demo/verification.json` |
| 对抗变异 | 错 delta、零检查数、漏级联失效均被抓出 | `tests/verify_core_artifact.py` |

独立复核器从 artifact 中的公开输入、权重、偏置和知识参数重新计算 delta、state 和 conclusion；不是只检查“文件存在”或重复读取程序自报的成功状态。

## 4. 本轮发现并已修正的问题

- **测试夹具误解仿射语义**：初版夹具用恒等权重，却期望 delta 只等于知识向量。统一改为零权重、零偏置的显式知识位移用例；通用仿射公式本身不改。
- **议程依赖重复维护**：初版要求节点和包各写一次依赖，容易漂移。节点未显式覆盖时自动继承包契约，若两者都写且不同则拒绝。
- **结果引用解析错误**：`state.0` 的默认目标及 `PackageResult` 属性遍历初版有误，测试暴露后修正为白名单字段解析。
- **参数计数夹具写错**：4 个权重＋2 个偏置实际为 6，不是 4；断言已按实际载荷修正。
- 所有过程失败输出保留在 `artifacts/core_red.txt`、`core_first_green.txt`、`core_second_run.txt`、`core_third_run.txt` 等文件，不冒充一次通过。

## 5. 尚未实现，不能外推

- 没有真实训练、梯度、预训练、后训练、专家复制生长或真实大张量。
- 没有共享知识池、自适应驻留／清退、留座复会、长会、多会或跨会议恢复。
- 议程卡只有版本字段进入事件；没有议程卡持久化、匹配、复用和自动现拆规划器。
- 适用条件目前仅实现 `domain` 精确匹配演示，不是通用 `valid_when` 表达式引擎。
- 内置算子只支持同步、确定性的 `depth=1`；其他声明会明确拒绝，不静默假装执行。
- 持久写入只在单进程、单写者合同下验证；没有跨进程文件锁、并发 CAS 或分布式事务。
- 没有性能对照，因此不能宣称提速、降内存或提高真实任务精度。

下一增量应是**带版本有效性的共享知识池与自适应策略测量**，前提是仍先记录质量与恢复成本；不能直接回到固定 7 秒／30 秒旧规则。
