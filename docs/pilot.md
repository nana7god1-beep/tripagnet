# 杭州行程重排试用

目标是比较人工与 Agent 辅助处理同一真实任务时，能否交付可执行方案、需要补查什么，以及完成耗时。首批安排 8–10 个经同意、去标识的杭州案例。可从晚点、闭馆、预约冲突、提前返程和报价变化中挑选。

## 登记和计时

把 `eval/pilot_template.json` 复制到 `.runtime/pilot-field/input.json`。每个任务固定原行程、变化、硬约束和两组共享的核验材料。保留来源、适用日期和采集时间。使用同一任务的两组处理者需要不同，可按任务交换处理方式，减少个人经验对结果的影响。

从阅读任务开始计时，到交付方案、明确待核验事项或记录失败为止。两组都把人工补查写进 `lookups`，把完成时间写进 `elapsed_seconds`。Agent 组用杭州在线模式，导出页面上的试用 JSON，可通过 `trip_record` 关联，路径相对于录入文件。只把统一格式的方案摘要放入 `answer`，删除产品名、处理者、自报耗时等会暴露来源的内容。每组记录结构如下，占位值需替换为实测数据。

```json
{
  "case_id": "HZ01",
  "arm": "agent",
  "operator": "T02",
  "elapsed_seconds": 180,
  "answer": "填写实际交付的日程、接驳、待核验事项及依据",
  "lookups": ["填写处理期间不得不人工补查的项目"],
  "trip_record": "records/HZ01.json"
}
```

人工组使用 `manual`，可以省略 `trip_record`。若没有生成可导出的行程，也可省略该字段，在 `answer` 写明结果和原因。只需要方案摘要和共享证据就能做盲审，完整试用记录留给事后定位问题。

## 盲审与汇总

```bash
python -m eval.pilot blind .runtime/pilot-field/input.json --output .runtime/pilot-field/blind.json
python -m eval.pilot summarize .runtime/pilot-field/input.json .runtime/pilot-field/reviews.json --output .runtime/pilot-field/summary.json
```

把 `blind.json` 给独立复核者，其中只有任务、证据和 A/B 方案。复核者先核对场馆、预约、已订酒店、预算和返程余量，再判断结果。`usable` 表示可采用，`pending` 表示依赖尚未核实，`infeasible` 表示依据充分且确实无解，`failed` 表示交付失败或存在无法接受的错误。把具体关键错误写进 `critical_errors`，待查或无解的理由写进 `note`。

```json
{
  "packet_id": "复制 blind.json 中的 packet_id",
  "reviewer": "R01",
  "rows": [
    {"case_id": "HZ01", "choice": "A", "outcome": "usable", "critical_errors": []},
    {"case_id": "HZ01", "choice": "B", "outcome": "pending", "critical_errors": [], "note": "待核验的项目"}
  ]
}
```

汇总分开报告各类结果、含关键错误的任务数和人工补查数。配对耗时差取两组都获评可采用的任务，正数表示 Agent 辅助组省时。缺处理记录或缺盲审的任务列出编号，不计入配对分母。盲审结果绑定录入快照，修改材料后需重新出包。

## 离线演练

`python -m eval.pilot dry-run` 复用 8 个既有杭州排程用例，生成录入、盲审、判定和汇总四份文件。参考组来自手写预期，另一组运行离线排程器。演练用来验证记录流程，报告中的人工耗时为空。

另有一批来自公开闭馆与复开放公告的历史任务，可用于试用者预演和来源追溯。[杭州公开公告复核](pilot-public-cases.md)
