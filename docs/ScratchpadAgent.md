# ScratchpadAgent 开发全流程回顾

> 本文用于回看本项目从零搭建 `scratchpad_agent.py` 的学习与开发过程。内容综合了此前开发对话、用户提供的运行日志，以及当前上传的 `scratchpad_agent.py` 源码。
>
> **范围说明：** 本项目当前目标是完成一个基于 DeepSeek API 的单任务 Scratchpad Agent 教学版，包含工具调用、Observation、工作记忆、上下文注入、销售分析工具和调用日志。本文不把 SQLite 持久化、任务状态管理、失败恢复、并发隔离等未实现能力描述为现成功能。

---

## 1. 项目目标与最终能力

本项目要实现的不是一个只会回答问题的普通聊天程序，而是一个能够围绕任务进行多轮决策的 Agent：

1. 接收用户任务。
2. 请求 DeepSeek 判断下一步行动。
3. 如果模型要求调用工具，由 Python Runtime 执行对应函数。
4. 把工具执行结果作为 Observation（工具消息）加入对话历史。
5. 将重要中间结果保存到 Scratchpad。
6. 在后续模型请求中，把 Scratchpad 内容注入 System Prompt。
7. 模型继续决策，必要时继续调用工具。
8. 模型给出最终回答。
9. 记录工具调用日志，便于观察程序执行过程。

当前示例业务是产品销售分析。测试数据包含 5 个产品，字段包括 `product_id`、`name`、`sales` 和 `cost`。

### 1.1 当前示例数据与预期结果

| 产品 | 销售额 | 成本 | 利润 | 毛利率 |
|---|---:|---:|---:|---:|
| 智能手机 | 120,000 | 80,000 | 40,000 | 33.33% |
| 笔记本电脑 | 200,000 | 150,000 | 50,000 | 25.00% |
| 无线耳机 | 80,000 | 30,000 | 50,000 | 62.50% |
| 智能手表 | 150,000 | 90,000 | 60,000 | 40.00% |
| 平板电脑 | 50,000 | 35,000 | 15,000 | 30.00% |
| **合计** | **600,000** | **385,000** | **215,000** | **35.83%** |

关键结论：

- 总销售额：600,000。
- 总成本：385,000。
- 总利润：215,000。
- 整体毛利率：35.83%。
- 销售额最高：笔记本电脑，200,000。
- 利润最高：智能手表，60,000。
- 产品毛利率最高：无线耳机，62.50%。

这些是示例数据的计算结果，不代表外部真实业务数据。

---

## 2. 开发环境与 DeepSeek API 接入

开发环境：

- 操作系统：Windows。
- IDE：PyCharm。
- Python 环境：项目虚拟环境 `.venv`。
- 包管理与运行：`uv`。
- 模型服务：DeepSeek Chat Completions API。
- SDK：`openai` Python SDK（通过兼容接口调用 DeepSeek）。
- 环境变量：`DEEPSEEK_API_KEY`，可选 `DEEPSEEK_MODEL`。

### 2.1 安装依赖

项目使用到的主要依赖：

```powershell
uv add openai python-dotenv
```

运行程序时使用项目环境：

```powershell
uv run python -m agent_learning.scratchpad_agent
```

如果项目尚未配置成可导入的 `src` 布局，也可以在 PyCharm 中使用已有的脚本运行配置，但应确保解释器指向项目 `.venv`。

### 2.2 配置 `.env`

在项目根目录创建 `.env`：

```dotenv
DEEPSEEK_API_KEY=你的真实_API_Key
DEEPSEEK_MODEL=deepseek-chat
```

注意：

- `.env` 不应提交到 Git。
- 不要把 API Key 写入源码、日志或 Markdown 文档。
- `DEEPSEEK_MODEL` 必须使用当前账户/API 支持的模型名称；示例值应按实际可用模型调整。

### 2.3 DeepSeekClient 的职责

当前源码中的 `DeepSeekClient` 负责：

1. 从环境变量读取 API Key 和模型名。
2. 创建 `OpenAI` 兼容客户端，`base_url` 指向 `https://api.deepseek.com`。
3. 构建 Chat Completions 请求。
4. 在提供工具 Schema 时传入 `tools` 和 `tool_choice="auto"`。
5. 返回 `response.choices[0].message`，供 Agent 读取 `content` 和 `tool_calls`。

模型只提出工具调用请求；模型本身不会直接执行本地 Python 函数。实际执行由后续的 Tool Dispatcher 完成。

---

## 3. 先建立工具调用闭环

这是 Agent 从“普通 LLM 请求”变成“能够采取行动的系统”的关键阶段。

### 3.1 工具调用的两部分

工具调用需要同时具备：

**A. 工具 Schema（告诉模型有哪些工具可用）**

Schema 描述：

- 工具名称。
- 工具用途。
- 参数类型。
- 必填参数。
- 是否允许额外参数。

例如，`find_top_product` 的参数 `metric` 只允许 `sales` 或 `profit`。

**B. Python 函数（真正执行操作）**

例如：

```python
def find_top_product(metric="sales"):
    ...
```

Schema 是模型侧的工具说明；Python 函数是 Runtime 侧的真实实现。两者必须在工具名称、参数含义和参数结构上保持一致。

### 3.2 ToolRegistry：工具注册表

`ToolRegistry` 维护工具名称到 Python 函数的映射：

```text
{
    "get_sales_data": get_sales_data_function,
    "calculate_sales_summary": calculate_sales_summary_function,
    ...
}
```

主要方法：

- `register(name, func)`：注册工具，拒绝重复名称。
- `get(name)`：根据名称查找函数。
- `list_tools()`：查看已注册工具名称。

Registry 不负责调用模型，也不负责执行具体业务计算；它只负责管理“名称—函数”的映射。

### 3.3 ToolDispatcher：工具执行分发器

模型返回工具调用请求后，Dispatcher：

1. 接收工具名称和参数字典。
2. 检查参数是否为 `dict`。
3. 从 Registry 找到函数。
4. 使用 `func(**arguments)` 执行。
5. 捕获工具执行异常。
6. 记录调用日志。
7. 返回统一结果结构。

成功示例：

```python
{
    "success": True,
    "result": 30
}
```

失败示例：

```python
{
    "success": False,
    "error": "找不到工具：unknown_tool"
}
```

这层把“模型提出调用”与“本地函数执行”分开，是 Agent Runtime 的核心边界。

---

## 4. Observation：工具结果如何回到模型

工具执行完成后，不能只把结果打印到终端。必须把结果交回模型，让模型根据结果继续决策。

在 Chat Completions 工具调用协议中，基本过程是：

1. 模型返回 Assistant 消息，其中包含 `tool_calls`。
2. Runtime 执行工具。
3. Runtime 把工具结果作为 `role="tool"` 的消息加入消息历史。
4. 下一轮请求把更新后的消息历史发送给模型。

典型 Tool Message：

```python
{
    "role": "tool",
    "tool_call_id": "模型返回的 tool_call.id",
    "content": "{\"success\": true, \"result\": 30}"
}
```

其中 `tool_call_id` 必须与对应 Assistant Tool Call 的 ID 一致，以便模型服务端知道这条结果对应哪个工具调用。

### 4.1 Observation 与 Scratchpad 的区别

两者不能混为一谈：

| 概念 | 作用 | 当前实现方式 |
|---|---|---|
| Observation | 告诉模型刚才工具执行了什么、返回了什么 | `role="tool"` 消息追加到 `messages` |
| Scratchpad | 保存任务过程中值得保留的关键中间状态 | `Scratchpad._storage` 字典 |
| 上下文注入 | 让后续模型请求看到 Scratchpad 内容 | `build_request_messages()` 修改请求副本中的 System Prompt |

Observation 通常保留工具调用结果；Scratchpad 则由 Agent/模型选择性保存更重要的结果，避免完全依赖长对话历史。

---

## 5. Scratchpad：实现工作记忆

`Scratchpad` 是当前任务的工作记忆容器，内部使用 Python 字典：

```python
self._storage = {}
```

每条记忆的结构：

```python
{
    "total_sales": {
        "value": 600000,
        "description": "全部产品总销售额"
    }
}
```

### 5.1 核心方法

- `write(key, value, description="")`：保存或覆盖一条记忆。
- `read(key)`：读取指定记忆；不存在时抛出 `KeyError`。
- `list_keys()`：列出所有记忆键。
- `to_prompt_text()`：把记忆格式化成适合模型阅读的文本。
- `clear()`：清空当前任务的工作记忆。

`to_prompt_text()` 会把 value 使用 `json.dumps(..., ensure_ascii=False, default=str)` 序列化，尽量保留结构化数据并正确显示中文。

### 5.2 为什么通过闭包把 Scratchpad 注入工具函数

源码中的 `create_scratchpad_tools(scratchpad)` 创建三个内部函数：

- `save_to_scratchpad`
- `read_from_scratchpad`
- `list_scratchpad_keys`

这些内部函数可以直接访问外层函数参数 `scratchpad`，这就是闭包（closure）。

概念示例：

```python
def create_scratchpad_tools(scratchpad):

    def save_to_scratchpad(key, value, description=""):
        return scratchpad.write(key, value, description)

    def read_from_scratchpad(key):
        return scratchpad.read(key)

    return {
        "save_to_scratchpad": save_to_scratchpad,
        "read_from_scratchpad": read_from_scratchpad
    }
```

模型调用工具时只需要传 `key`、`value` 等业务参数，不需要知道 Python 中 Scratchpad 对象的地址或内部结构。

同样的闭包注入方式也用于 `create_sales_tools(store)`：所有销售分析工具共享同一个 `SalesDataStore` 实例。

---

## 6. Scratchpad 上下文注入机制

这是本项目最重要的学习点之一。

仅仅把数据写进 Python 的 `Scratchpad._storage`，并不意味着 LLM 自动知道这些数据。Python 对象不会自动进入模型上下文。

因此，需要在每次请求模型之前，把 Scratchpad 转成文本并加入请求消息。

### 6.1 build_request_messages() 做了什么

当前函数的步骤：

1. 复制 `messages` 列表，避免直接修改原始消息历史。
2. 检查消息不为空。
3. 检查第一条消息必须是 `system`。
4. 读取原始 System Prompt。
5. 调用 `scratchpad.to_prompt_text()` 获取当前工作记忆。
6. 把工作记忆和使用规则拼接到增强版 System Prompt。
7. 用增强版 System Prompt 替换请求副本的第一条消息。
8. 返回请求消息副本。

逻辑示意：

```text
原始 System Prompt
        +
Scratchpad 当前内容
        +
工作记忆使用规则
        ↓
增强版 System Prompt
        ↓
本轮发给 LLM 的 request_messages
```

### 6.2 为什么不直接修改原始 messages

Agent 会进行多轮调用。如果每轮都把 Scratchpad 文本直接追加到原始 System Prompt，容易重复累积旧记忆内容。

当前做法是：

- `messages` 保存原始对话历史。
- `request_messages` 是每轮临时构建的请求副本。
- Scratchpad 每轮重新读取最新状态并注入请求副本。

因此，Scratchpad 更新后，下一轮请求就能看到新内容，而原始 System Prompt 不会被反复污染。

### 6.3 注入时机

Scratchpad 内容是在每一轮调用 LLM **之前**注入的。

例如：

```text
第 1 轮请求：Scratchpad 为空
        ↓
模型要求调用 get_sales_data
        ↓
Runtime 执行工具，结果加入 Observation
        ↓
第 2 轮请求：重新构建消息
        ↓
如果 Scratchpad 已写入内容，则注入最新内容
        ↓
模型继续决策
```

如果某轮工具调用写入了 Scratchpad，模型通常在下一轮请求时看到这条新记忆。

需要注意：如果同一条 Assistant 响应中包含多个并列 Tool Calls，当前 Runtime 会按顺序执行这些调用，但不会在每个工具调用之间重新请求模型。因此，同一批调用中的后一个调用并不会经历一次新的 LLM 上下文注入；下一轮模型请求才会读取最新 Scratchpad。

---

## 7. 销售数据与业务工具

### 7.1 SalesDataStore

`SalesDataStore` 保存当前任务使用的产品原始数据：

- `set_products(products)`：深拷贝并保存数据。
- `get_products()`：返回深拷贝，避免外部工具修改内部数据。
- `clear()`：清空数据。

如果尚未加载数据就调用 `get_products()`，会抛出 `RuntimeError`。

### 7.2 create_sales_tools(store)

该工厂函数通过闭包让多个工具共享同一个 `SalesDataStore`：

- `get_sales_data()`：加载示例产品数据并写入 Store。
- `calculate_sales_summary()`：计算产品数、总销售额、总成本、总利润和整体毛利率。
- `calculate_product_metrics()`：逐个计算产品利润和毛利率。
- `find_top_product(metric)`：查找销售额或利润最高的产品，支持并列第一。

### 7.3 数据校验

`validate_products()` 会检查：

- 数据不为空。
- 每条产品记录是字典。
- `sales` 和 `cost` 是数字。
- 不接受布尔值作为数字。
- 数值必须有限，不能是 NaN 或 Infinity。
- 销售额和成本不能为负数。

这是工具层的输入数据保护。当前校验还没有覆盖所有业务字段，例如产品 ID、名称是否存在等。

### 7.4 工具 Schema 与 Python 工具实现的对应关系

当前工具 Schema 分为：

- `TOOLS`：`get_sales_data`。
- `CALCULATION_TOOL_SCHEMAS`：销售汇总、产品指标、最高指标产品。
- `SCRATCHPAD_TOOL_SCHEMAS`：保存、读取、列出工作记忆。

`create_default_agent()` 把这些 Schema 合并后传给 LLM，同时把对应 Python 函数注册到 Registry。Schema 名称必须与 Registry 注册名称一致。

---

## 8. CallLogger：工具调用日志

`CallLogger` 将事件追加写入 JSONL 文件，默认路径：

```text
logs/tool_calls.jsonl
```

JSONL 的特点是每一行都是一条独立 JSON 对象，适合逐条追加。

### 8.1 当前日志能力

`log_event(event, **fields)`：

- 生成带时区的 ISO 时间戳。
- 写入事件名和额外字段。
- 使用 `ensure_ascii=False` 保留中文。
- 使用追加模式写入文件。
- 捕获 `OSError`，避免日志写入失败直接中断 Agent。

`log_tool_call(...)` 记录：

- `run_id`：一次 Agent 任务的 ID。
- `call_id`：一次模型工具调用的 ID。
- `tool_name`：工具名称。
- `arguments`：工具参数。
- `success`：是否成功。
- `duration_ms`：执行耗时。
- `result`：工具结果。
- `error`：错误信息。

`read_events(run_id=None)` 可以读取所有事件，也可以按 `run_id` 过滤。

### 8.2 日志和业务结果的区别

日志是观察与排查用的数据，不是 Scratchpad，也不是模型对话消息。日志文件不会自动注入 LLM 上下文。

---

## 9. ScratchpadAgent 封装

当底层组件分别完成后，使用 `ScratchpadAgent` 将它们组合起来。

构造函数注入：

- `llm`
- `dispatcher`
- `scratchpad`
- `sales_store`
- `call_logger`
- `tools`
- `system_prompt`
- `max_steps`

### 9.1 核心方法

| 方法 | 职责 |
|---|---|
| `_build_initial_messages(task)` | 构造 System 和 User 消息 |
| `_serialize_response(response)` | 将模型消息序列化为可加入历史的字典 |
| `_get_finish_reason(response)` | 尝试读取结束原因 |
| `_execute_tool_call(tool_call, run_id)` | 解析参数并交给 Dispatcher 执行，构造 Tool Message |
| `solve(task)` | Agent 主循环 |
| `reset()` | 清空 Scratchpad 和 SalesDataStore |
| `get_memory()` | 获取当前工作记忆文本 |
| `get_execution_logs(run_id=None)` | 读取最近一次或指定任务日志 |

### 9.2 solve() 主循环

当前实现的主要流程：

1. 校验任务字符串非空。
2. 生成 `run_id`。
3. 重置 Scratchpad 和 SalesDataStore。
4. 构造初始消息历史。
5. 记录 `agent.started`。
6. 进入最多 `max_steps` 轮的循环。
7. 每轮先调用 `build_request_messages()` 注入最新 Scratchpad。
8. 记录 `llm.request`。
9. 调用 `self.llm.chat(messages=request_messages, tools=self.tools)`。
10. 读取 `tool_calls`，记录 `llm.response`。
11. 把 Assistant 响应加入消息历史。
12. 如果没有工具调用，则把模型文本作为最终回答返回。
13. 如果有工具调用，逐个执行并把 Tool Message 加入消息历史。
14. 下一轮重新注入最新 Scratchpad。
15. 达到最大轮数则返回失败结果。

### 9.3 为什么需要 max_steps

模型可能连续要求调用工具，或者因为提示词和工具结果不充分而无法结束。

`max_steps` 提供一个简单的执行轮数上限，避免 Agent 无限循环。它是执行次数限制，不是失败恢复或任务状态管理。

---

## 10. create_default_agent()：依赖组装

`create_default_agent()` 是工厂函数，也是当前程序的组装入口。

它按顺序创建：

1. DeepSeekClient（如果调用者没有注入自定义 LLM）。
2. Scratchpad。
3. SalesDataStore。
4. ToolRegistry。
5. 销售工具函数。
6. Scratchpad 工具函数。
7. CallLogger。
8. ToolDispatcher。
9. 合并后的工具 Schema。
10. ScratchpadAgent。

这体现了依赖注入：Agent 本身不负责创建所有底层对象，而是由外部工厂完成对象创建，再把依赖传给 Agent。

好处是可以替换 LLM，例如测试时注入 Fake LLM；也可以独立测试 Dispatcher、Scratchpad 和业务工具。

---

## 11. 自动化测试开发过程

开发过程先对组件进行单元测试，再考虑对 Agent 主循环做集成测试。

### 11.1 已在开发过程中展示并运行的 16 项测试

用户曾提供一份 `unittest` 执行输出，显示：

```text
Ran 16 tests
OK
```

当时覆盖了：

- CallLogger JSONL 写入。
- SalesDataStore 数据加载、未加载读取、外部修改隔离。
- 销售汇总。
- 产品指标。
- 销售额最高产品。
- 利润最高产品。
- 非法 metric。
- Scratchpad 写入、读取、列 key、缺失 key、清空。
- ToolDispatcher 成功调用、未知工具、非法参数。

其中未知工具和非法参数测试会在日志中打印异常堆栈，但测试结果为 `ok`，因为测试的目的就是验证异常被 Dispatcher 捕获并转换为失败结果。

### 11.2 测试命令

在项目根目录执行：

```powershell
uv run python -m unittest discover -s tests -v
```

如果使用 `src` 布局，需确保项目已正确安装到虚拟环境，或者 `pyproject.toml` 已正确配置包发现。

### 11.3 当前上传文件与测试记录的边界

当前上传的 `scratchpad_agent.py` 文件中包含 `test_call_logger()` 手动测试函数，但没有包含此前运行的完整 `tests/test_scratchpad_agent.py` 文件。

此前对话中曾提出一项 FakeLLM Agent 集成测试作为后续步骤，但当前上传源码本身不能证明这项集成测试已经执行通过。因此：

- 可以确认：用户曾提供 16 项单元测试全部通过的终端输出。
- 不能仅凭当前上传文件确认：后续建议的第 17 项 Agent 集成测试已运行通过。
- 若要回归验证当前版本，应保留独立的 `tests/` 测试文件，并重新执行测试命令。

---

## 12. 当前源码审查：需要注意的问题

以下内容是针对本次上传的 `scratchpad_agent.py` 源码本身的检查结果。它们不代表所有问题都会在每次运行时出现，但会影响可维护性或特定场景的正确性。

### 12.1 重要问题：模块顶层创建了一个未使用的 OpenAI client

源码在模块导入时执行：

```python
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)
```

但真正请求 API 的是 `DeepSeekClient.__init__()` 中创建的 `self.client`。顶层 `client` 没有被使用。

潜在影响：如果环境变量未配置，模块导入时就可能因缺少 API Key 抛出 SDK 异常，导致单元测试甚至无法导入模块；这也会使 `DeepSeekClient` 中自定义的缺少 Key 提示没有机会执行。

建议：删除顶层 `client = OpenAI(...)`，只在 `DeepSeekClient` 初始化时检查 Key 并创建客户端。

### 12.2 重要问题：`if __name__ == "__main__"` 出现在类定义之前

当前文件在 `test_call_logger()` 后、`ScratchpadAgent` 类定义前有：

```python
if __name__ == "__main__":
    test_call_logger()
```

文件末尾还有一个 `if __name__ == "__main__":` 用于创建并运行 Agent。

直接运行脚本时，第一个入口会先执行测试函数，然后 Python 继续向下定义 `ScratchpadAgent`，最后再执行第二个入口。因此程序会先跑一次测试，再运行 Agent，容易造成重复执行和入口职责不清。

建议：删除中间的 `main guard`，把需要的测试放进独立 `tests/` 文件；脚本入口只保留文件末尾的一处。

### 12.3 MockLLM 与当前 ScratchpadAgent 接口不兼容

当前源码中的 `MockLLM` 提供：

```python
generate(problem, observations, scratchpad)
```

而 `ScratchpadAgent.solve()` 调用的是：

```python
self.llm.chat(messages=request_messages, tools=self.tools)
```

并且 Agent 期待返回对象具有 `.tool_calls`、`.content` 和 `.model_dump()` 等属性。

因此当前 `MockLLM` 不是可以直接注入 `ScratchpadAgent` 的 Fake LLM。它属于早期另一种 Agent 接口的遗留示例；当前主流程实际使用 `DeepSeekClient.chat()`。

建议：如果暂时不需要旧版 MockLLM，就删除它和仅供它使用的旧式工具函数；如果希望用于测试，应按当前 `chat()` 接口实现 FakeLLM 和模拟响应对象。

### 12.4 `_get_finish_reason()` 对当前实际返回对象读取不到真实结束原因

`DeepSeekClient.chat()` 返回的是 `response.choices[0].message`，即消息对象。它通常有 `content` 和 `tool_calls`，但没有 ChatCompletion 外层的 `choices[0].finish_reason`。

而 `ScratchpadAgent._get_finish_reason()` 先尝试 `response.finish_reason`，再尝试 `response.choices`，最后返回 `"unknown"`。

因此当前日志中的 `finish_reason` 很可能一直是 `"unknown"`。不过主循环当前只用 `tool_calls` 是否为空来判断是否结束，尚未用 `finish_reason` 控制流程。

建议：如果需要真实结束原因，让 `DeepSeekClient.chat()` 返回外层 completion，或返回 `(message, finish_reason)`；然后统一调整 Agent 读取逻辑。若暂时不需要，可删除该日志字段，避免误以为记录的是服务端真实结束原因。

### 12.5 Scratchpad 当前保存对象引用，没有深拷贝

`Scratchpad.write()` 直接保存传入的 `value`，`Scratchpad.read()` 直接返回内部 value。

如果写入的是 dict/list，外部代码拿到读取结果后修改它，可能直接修改 Scratchpad 内部数据。

当前示例主要保存简单数字和产品字典，通常能正常工作；但若希望隔离更可靠，建议在写入和读取时使用 `copy.deepcopy()`。

### 12.6 日志写入失败会被吞掉，但读取日志的异常未处理

`log_event()` 捕获 `OSError` 并记录异常，符合“日志故障不应轻易中断主任务”的教学取舍。

但 `read_events()` 没有捕获文件读取权限错误等 `OSError`。如果日志文件无法读取，`get_execution_logs()` 可能抛出异常。

当前使用场景可先保持简单；若需要更健壮的日志查询，再补充错误处理。

### 12.7 其他可整理项

- `MockLLM` 以及顶层的旧式 `get_sales_data()`、`calculate_total_sales()`、`find_top_product()` 没有接入当前 `create_default_agent()` 的工具注册流程，容易与新版本工具混淆。
- `max_steps` 当前没有验证是否为正整数。
- 模型没有返回工具调用时，Agent 直接把 `content or ""` 作为成功答案；没有进一步判断是否为空内容或异常结束原因。
- `_execute_tool_call()` 对 JSON 参数解析失败会记录 `tool.invalid_arguments`，但不会产生常规 `tool.call` 记录；因此仅统计 `tool.call` 时不会把这类调用计入工具调用次数。
- `CallLogger` 记录工具参数和结果。真实业务中应避免记录 API Key、密码、个人信息等敏感内容，并考虑限制大结果的长度。
- 当前 `ScratchpadAgent` 的实例状态不是为并发任务设计的。两个任务同时调用同一个实例，会共享 Scratchpad 和 SalesDataStore。当前教学版应按一次只执行一个任务使用。

### 12.8 当前版本最建议先做的最小修正

在不扩展项目功能的前提下，优先处理：

1. 删除模块顶层未使用的 `client = OpenAI(...)`。
2. 删除类定义之前的 `if __name__ == "__main__": test_call_logger()`，只保留文件末尾一个运行入口。
3. 删除或明确隔离旧版 `MockLLM` 和未注册的旧式工具函数，避免误以为它们已接入当前 Runtime。
4. 修正 `finish_reason` 的返回/读取方式，或者暂时不记录该字段。
5. 考虑对 Scratchpad 的可变对象做深拷贝。

这些属于当前源码清理和正确性改进，不涉及新增 SQLite、持久化、失败恢复或任务状态管理。

---

## 13. 完整执行流程图

下面的 Mermaid 图描述当前 DeepSeek 路径的主要执行闭环。

```mermaid
flowchart TD
    A[用户提交 task] --> B[ScratchpadAgent.solve]
    B --> C[生成 run_id 并 reset]
    C --> D[构建初始 messages<br/>system + user]
    D --> E[进入 Agent Loop<br/>step <= max_steps]
    E --> F[build_request_messages]
    F --> G[读取 Scratchpad.to_prompt_text]
    G --> H[将记忆注入请求副本的 System Prompt]
    H --> I[DeepSeekClient.chat]
    I --> J{模型是否返回 tool_calls?}

    J -- 否 --> K[读取 response.content]
    K --> L[记录 agent.completed]
    L --> M[返回最终 answer、run_id、steps、memory]

    J -- 是 --> N[保存 Assistant Tool Call 消息]
    N --> O[逐个解析 tool_call.arguments]
    O --> P[ToolDispatcher.execute]
    P --> Q[ToolRegistry.get]
    Q --> R[执行注册的 Python 工具]
    R --> S{工具成功?}
    S -- 是 --> T[构造 success/result]
    S -- 否 --> U[捕获异常并构造 success/error]
    T --> V[CallLogger 记录 tool.call]
    U --> V
    V --> W[构造 role=tool 的 Observation]
    W --> X[追加到 messages]
    X --> Y{本轮 tool_calls 是否处理完?}
    Y -- 否 --> O
    Y -- 是 --> Z[下一轮 Agent Loop]
    Z --> F

    R -. 工具可能写入 .-> AA[Scratchpad.write]
    AA -. 下一轮重新读取并注入 .-> G

    E --> AB{达到 max_steps?}
    AB -- 是 --> AC[记录 max_steps_reached]
    AC --> AD[返回执行轮数超限]
```

### 13.1 记忆写入与下一轮注入的时序

```mermaid
sequenceDiagram
    participant A as ScratchpadAgent
    participant M as DeepSeek
    participant D as ToolDispatcher
    participant T as save_to_scratchpad
    participant S as Scratchpad

    A->>S: 读取当前工作记忆
    S-->>A: 当前记忆文本
    A->>M: 发送增强 System Prompt + messages
    M-->>A: 返回 save_to_scratchpad 工具调用
    A->>D: 执行工具调用
    D->>T: 调用保存工具
    T->>S: write(key, value, description)
    S-->>T: 保存结果
    T-->>D: 工具结果
    D-->>A: 返回 Tool Message
    A->>A: 将 Observation 追加到消息历史
    Note over A,S: 开始下一轮
    A->>S: 再次读取最新工作记忆
    S-->>A: 返回刚刚保存的内容
    A->>M: 新请求中注入最新 Scratchpad
    M-->>A: 基于 Observation 和工作记忆继续决策
```

---

## 14. 当前项目的目录与运行建议

当前上传源码是一份单文件教学实现。可以先保持单文件，等理解稳定后再拆分模块。

建议项目结构：

```text
agent_learning/
├── .env
├── pyproject.toml
├── src/
│   └── agent_learning/
│       ├── __init__.py
│       └── scratchpad_agent.py
├── tests/
│   └── test_scratchpad_agent.py
└── logs/
    └── tool_calls.jsonl
```

### 14.1 运行 Agent

```powershell
uv run python -m agent_learning.scratchpad_agent
```

前提是 `src` 布局已正确配置并安装到当前虚拟环境。

### 14.2 运行测试

```powershell
uv run python -m unittest discover -s tests -v
```

### 14.3 查看日志

打开：

```text
logs/tool_calls.jsonl
```

每一行是一条 JSON 事件。可使用编辑器查看，也可以用 Python 逐行 `json.loads()` 读取。

---

## 15. 一次完整任务的心智模型

回看代码时，可以始终记住以下分工：

| 组件 | 需要回答的问题 |
|---|---|
| DeepSeek / LLM | 下一步应该做什么？需要调用哪个工具？ |
| Tool Schema | 模型可以请求哪些工具？参数格式是什么？ |
| ToolRegistry | 这个工具名称对应哪个 Python 函数？ |
| ToolDispatcher | 如何调用函数、捕获异常并统一返回？ |
| 工具函数 | 如何完成实际业务计算或记忆读写？ |
| Observation | 刚才工具执行的结果是什么？ |
| Scratchpad | 哪些中间结果值得跨轮保留？ |
| build_request_messages | 如何让下一轮模型看到最新工作记忆？ |
| CallLogger | 发生了哪些调用、成功与否、耗时多少？ |
| ScratchpadAgent | 如何把上述组件组织成完整的多轮执行循环？ |
| create_default_agent | 如何创建组件并完成依赖注入？ |

最重要的区别：

- **LLM 负责决策，不负责执行本地 Python 函数。**
- **Dispatcher 负责执行，不负责决定业务目标。**
- **Observation 保存工具返回结果并进入对话历史。**
- **Scratchpad 保存被选择的重要中间状态。**
- **上下文注入让 Scratchpad 在下一轮模型请求中可见。**

---

## 16. 当前实现边界

当前版本已经覆盖：

- DeepSeek Chat Completions 接入。
- Function Calling 工具 Schema。
- Python 工具注册与分发。
- 工具执行结果回传为 Observation。
- Scratchpad 写入、读取、列 key、清空。
- 闭包将 Scratchpad 和 SalesDataStore 注入工具。
- 每轮请求前的 Scratchpad System Prompt 注入。
- 销售数据加载、汇总、产品指标和排名。
- JSONL 工具调用日志。
- 最大模型决策轮数限制。
- 组件级单元测试开发过程。

当前版本**没有实现**：

- SQLite 或其他数据库持久化。
- 进程退出后的 Scratchpad 恢复。
- 多任务状态管理或并发任务隔离。
- 工具失败后的自动重试或补偿。
- API 请求重试策略。
- 断点续跑或崩溃恢复。
- 完整的分布式追踪系统。
- 用户权限、工具审批或沙箱隔离。

这些都不属于本阶段交付范围。

---

## 17. 回看代码的推荐顺序

以后重新打开项目时，建议按这个顺序阅读：

1. `Scratchpad`：先理解工作记忆的数据结构。
2. `build_request_messages()`：理解工作记忆如何进入模型上下文。
3. `SalesDataStore`：理解业务数据由谁持有。
4. `create_sales_tools()`：理解闭包如何共享 Store，以及工具如何计算业务指标。
5. `create_scratchpad_tools()`：理解闭包如何把 Scratchpad 注入工具。
6. Schema 常量：理解模型如何知道工具名称和参数。
7. `ToolRegistry`：理解工具名称如何映射到函数。
8. `CallLogger`：理解工具调用日志如何落盘。
9. `ToolDispatcher`：理解模型请求如何变成本地函数执行。
10. `DeepSeekClient`：理解请求如何发送给模型。
11. `ScratchpadAgent._execute_tool_call()`：理解单次工具调用如何完成。
12. `ScratchpadAgent.solve()`：理解整个 Agent Loop。
13. `create_default_agent()`：理解所有依赖如何组装。
14. 文件末尾运行入口：理解如何启动任务。

---

## 18. 总结

ScratchpadAgent 的核心并不是某一个复杂类，而是一个清晰的循环：

```text
用户任务
  ↓
LLM 决策
  ↓
工具调用请求
  ↓
Python Runtime 分发并执行
  ↓
Observation 返回消息历史
  ↓
重要结果写入 Scratchpad
  ↓
下一轮请求注入最新工作记忆
  ↓
LLM 继续决策
  ↓
最终回答
```

理解这个循环，就理解了本项目的核心。

开发过程中最值得记住的三个设计点：

1. **工具调用是协议与执行的分离。** 模型给出结构化调用请求，Python Runtime 才是真正执行函数的一方。
2. **Observation 与 Scratchpad 分工不同。** Observation 记录工具刚刚返回了什么；Scratchpad 保存任务后续仍然需要的重要结果。
3. **上下文注入发生在每轮 LLM 请求之前。** Scratchpad 的 Python 内存不会自动被模型看到，必须主动转换为文本并放入请求消息。

本项目当前阶段到此为止：保持单任务、内存型 Scratchpad 和 JSONL 调用日志，先确保核心执行闭环清晰、可运行、可测试。
