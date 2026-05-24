# Agent Loop Evidence Lab

一个**从 0 到接近 Coding Agent** 的 Python 教程项目：用 7 个逐步升级的 loop，把“会调用工具的聊天机器人”推进到“有证据包、有验证、有反思、有记忆、有可视化 trace 的 Agent Loop”。

对应博客观点：**Agent Loop 是控制流；可靠性来自 Evidence Loop。任务完成不能靠 Agent 自称，必须靠可审计证据。**

## 真实 LLM 支持（GitHub Copilot）

默认走 `MockLLM`（确定性、无需联网，CI 友好）。
切换到真实模型走 GitHub Copilot 订阅的 OpenAI 兼容接口：

```bash
# 1) 一次性 device flow 授权（拿 Copilot-scoped token）
export COPILOT_CLIENT_ID=Ov23li8tweQw6odWQebz   # 公开的 VS Code Copilot Client ID
python -m agent_loop_lab.copilot_client login   # 浏览器走 device flow，token 落地 ~/.config/agent_loop_lab/auth.json

# 2) 切到 copilot 后端跑任意 loop
export AGENT_LOOP_LLM=copilot
python -m agent_loop_lab.cli 03 "compute 21 * 19" --html
```

设计原则：**工具仍是确定的**。LLM 只负责"思考点"
（选工具、写 plan / hypothesis / reflection），
所有动作和验证仍走 deterministic 工具 —— 这是 Evidence Loop 的核心。
`AGENT_LOOP_LLM=mock` 是兜底，离线/CI 可跑。

## 快速开始

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
pytest -q
python -m agent_loop_lab.cli 01 "what is 2 + 3?" --html
python -m agent_loop_lab.cli 07 "fix the broken add function" --html
```

输出会写到 `runs/latest/`：

- `loopXX.log`：人类可读日志
- `loopXX.trace.json`：结构化事件轨迹
- `loopXX.trace.html`：可视化网页
- `coding_workspace/`：第 7 关 coding agent 的临时工作区

## 7 个 Loop 的升级路线

| Loop | 名称 | 新增能力 | 还缺什么 |
|---|---|---|---|
| 01 | Basic Function Call | 最小 `think -> tool -> observe -> final` | 没验证，模型说完就算 |
| 02 | Typed Tools + Errors | 工具 schema、错误处理、结构化 observation | 仍没有独立完成标准 |
| 03 | Plan-and-Execute | 先规划，再执行多步 | plan 完成不等于任务完成 |
| 04 | Evidence Loop | `Done Definition -> Evidence Package -> Validator` | 失败后还不会自修复 |
| 05 | Reflexion Retry | 验证失败后把 failure 转为 reflection 并重试 | 经验还不能跨任务保留 |
| 06 | Memory Agent | 持久化 lesson，下一轮检索使用 | 还没进入真实代码环境 |
| 07 | Mini Coding Agent | 建 workspace、复现失败、patch、跑测试、生成证据 | 还可继续接入真实 LLM / sandbox / PR |

## 核心目录

```text
src/agent_loop_lab/
  core.py       # TraceEvent / EvidencePackage / ToolRegistry / calculator / shell
  runner.py     # 7 个 loop 的实现
  memory.py     # JSON durable memory
  visualize.py  # trace.json -> trace.html
  cli.py        # 命令行入口
tests/
  test_agent_loops.py
```

## Loop 04：Evidence Loop 的关键结构

```python
evidence = EvidencePackage(
    goal=goal,
    done_definition=["calculator result exists", "independent validator agrees"],
)
evidence.artifacts["candidate"] = result
evidence.validations.append(
    Validation("independent_arithmetic_validator", passed, expected, result)
)
evidence.decide()  # pass / fail
```

这里的重点不是“Agent 觉得自己做完了”，而是：

1. 先定义 done definition；
2. 再采集 artifact；
3. 再用 validator 检查 artifact；
4. 最后由 evidence verdict 决定是否完成。

## Loop 07：Mini Coding Agent

第 7 关模拟 coding agent 的最小闭环：

1. 创建隔离 workspace；
2. 写入一个有 bug 的函数和测试；
3. 运行测试，复现 RED；
4. 根据失败日志诊断；
5. 修改代码；
6. 再跑测试，拿到 GREEN；
7. 把两次测试日志写入 Evidence Package；
8. 输出 trace JSON / HTML。

这就是生产级 coding agent 的最小骨架：**不是“我改好了”，而是“这里是失败复现、补丁、通过日志和可审计 trace”。**

## 可视化 Trace

```bash
python -m agent_loop_lab.cli 07 "fix the broken add function" --run-dir runs/demo07 --html
open runs/demo07/loop07.trace.html
```

HTML 会把每一步 `act / observe / validate / reflection / memory` 按时间线展示出来。

## 设计边界

为了教程清晰，本项目默认使用一个 deterministic fake model，而不是直接接 OpenAI/Claude API。你可以把 `runner.py` 中的“模型决策”替换成真实 LLM function calling，但建议保留：

- typed tools；
- trace logger；
- evidence package；
- programmatic validators；
- retry/reflection；
- durable memory。

这些才是 Agent Loop 从 demo 走向工程系统的骨架。
