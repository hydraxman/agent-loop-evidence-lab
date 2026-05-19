# Loop Progression Notes

## 01 Basic Function Call
- 算法思想：ReAct 最小形式中的 action/observation。
- 风险：final answer 没有外部验证。

## 02 Typed Tools
- 算法思想：把工具调用变成结构化接口，错误也进入 observation。
- 风险：工具成功不等于任务完成。

## 03 Plan-and-Execute
- 算法思想：规划器负责拆解，执行器逐步调用工具。
- 风险：计划是中间产物，不是 evidence。

## 04 Evidence Loop
- 算法思想：done definition + artifact + validator + verdict。
- 关键：任务完成由验证器决定，不由模型自称。

## 05 Reflexion Retry
- 算法思想：失败验证结果进入下一轮上下文，形成自我修正。
- 关键：reflection 必须绑定失败证据，否则容易变成空话。

## 06 Memory Agent
- 算法思想：把可复用 lesson 存入 durable memory，跨 episode 检索。
- 风险：记忆污染，所以生产系统需要写入门禁和过期策略。

## 07 Mini Coding Agent
- 算法思想：SWE-agent / OpenHands / Claude Code 类系统的最小形态：workspace + shell + edit + test + evidence。
- 关键：RED/GREEN 测试日志是最强 evidence。
