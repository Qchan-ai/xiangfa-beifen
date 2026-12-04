# 帝鸿第二阶段数值基线

- 状态：BASELINE_ESTABLISHED
- 每组每侧正式样本：100
- Oracle 自检：{'equivalent_candidate_passed': True, 'incorrect_logits_failed': True, 'incorrect_label_failed': True, 'missing_knowledge_failed': True}
- 本报告只做机制基线，不作大模型性能或优化 ACCEPT 结论。

| 对照 | 基线中位 wall ms | 候选中位 wall ms | 基线−候选中位差 [95% bootstrap] | 基线装/命中 | 候选装/命中 |
|---|---:|---:|---:|---:|---:|
| framework_overhead | 0.056000 | 0.105700 | -0.050750 [-0.051500, -0.049600] | 100/0 | 100/0 |
| knowledge_reuse | 0.103900 | 0.099200 | 0.006200 [0.004750, 0.006651] | 100/0 | 1/99 |

差值为基线减候选；wall/CPU 为正值时表示候选耗时更低。区间只描述当前数值 workload，不能外推。
逐次 process_time 若大量量化为零或低于十个系统报告 tick，只保留原值并标记有效分辨率不足，不据此作 CPU 结论。
原始顺序、所有输出、失败原因、预热和逐次资源增量分别保存在 raw_samples.jsonl 与 warmup_samples.jsonl。
