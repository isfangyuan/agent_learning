import json
import tempfile
import unittest

from pathlib import Path

from agent_learning.scratchpad_agent import (
    SalesDataStore,
    create_sales_tools,
    Scratchpad,
    ToolRegistry,
    ToolDispatcher,
    CallLogger,
    create_default_agent,
)


class TestSalesDataStore(unittest.TestCase):
    """测试业务数据存储器"""

    def setUp(self):
        self.store = SalesDataStore()

    def test_load_sales_data(self):

        tools = create_sales_tools(self.store)

        result = tools["get_sales_data"]()

        self.assertEqual(result["count"], 5)

        self.assertEqual(len(self.store.get_products()), 5)

    def test_data_is_not_modified_externally(self):

        tools = create_sales_tools(self.store)

        tools["get_sales_data"]()

        products = self.store.get_products()

        products[0]["sales"] = 999999999

        original = self.store.get_products()

        self.assertEqual(original[0]["sales"], 120000)

    def test_get_before_loading(self):

        with self.assertRaises(RuntimeError):
            self.store.get_products()


class TestSalesTools(unittest.TestCase):
    """测试销售分析工具"""

    def setUp(self):

        self.store = SalesDataStore()

        self.tools = create_sales_tools(self.store)

        # 先加载数据
        self.tools["get_sales_data"]()

    def test_sales_summary(self):

        result = self.tools["calculate_sales_summary"]()

        self.assertEqual(result["total_sales"], 600000)

        self.assertEqual(result["total_cost"], 385000)

        self.assertEqual(result["total_profit"], 215000)

        self.assertEqual(result["gross_margin_percent"], 35.83)

    def test_product_metrics(self):

        result = self.tools["calculate_product_metrics"]()

        self.assertEqual(len(result), 5)

        self.assertEqual(result[0]["profit"], 40000)

        self.assertEqual(result[2]["gross_margin_percent"], 62.5)

    def test_top_sales_product(self):

        result = self.tools["find_top_product"](metric="sales")

        self.assertEqual(result["metric_value"], 200000)

        self.assertEqual(result["top_products"][0]["name"], "笔记本电脑")

    def test_top_profit_product(self):

        result = self.tools["find_top_product"](metric="profit")

        self.assertEqual(result["metric_value"], 60000)

        self.assertEqual(result["top_products"][0]["name"], "智能手表")

    def test_invalid_metric(self):

        with self.assertRaises(ValueError):
            self.tools["find_top_product"](metric="invalid")


class TestScratchpad(unittest.TestCase):
    """测试工作记忆"""

    def setUp(self):
        self.scratchpad = Scratchpad()

    def test_write_and_read(self):

        self.scratchpad.write("total_sales", 600000, "所有产品的总销售额")

        result = self.scratchpad.read("total_sales")

        self.assertEqual(result, 600000)

    def test_list_keys(self):

        self.scratchpad.write("total_sales", 600000)

        self.scratchpad.write("top_product", "笔记本电脑")

        self.assertEqual(
            set(self.scratchpad.list_keys()), {"total_sales", "top_product"}
        )

    def test_read_missing_key(self):

        with self.assertRaises(KeyError):
            self.scratchpad.read("unknown_key")

    def test_clear(self):

        self.scratchpad.write("total_sales", 600000)

        self.scratchpad.clear()

        self.assertEqual(self.scratchpad.list_keys(), [])


class TestToolDispatcher(unittest.TestCase):
    """测试工具执行分发器"""

    def setUp(self):

        self.registry = ToolRegistry()

        self.registry.register("add", lambda a, b: a + b)

        self.dispatcher = ToolDispatcher(self.registry)

    def test_execute_success(self):

        result = self.dispatcher.execute("add", {"a": 10, "b": 20})

        self.assertTrue(result["success"])

        self.assertEqual(result["result"], 30)

    def test_execute_unknown_tool(self):

        result = self.dispatcher.execute("unknown", {})

        self.assertFalse(result["success"])

        self.assertIn("找不到工具", result["error"])

    def test_invalid_arguments(self):

        result = self.dispatcher.execute("add", [])

        self.assertFalse(result["success"])


class TestCallLogger(unittest.TestCase):
    """测试调用日志"""

    def test_write_jsonl(self):

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "calls.jsonl"

            call_logger = CallLogger(log_path)

            call_logger.log_tool_call(
                call_id="test_001",
                tool_name="test_add",
                arguments={"a": 10, "b": 20},
                success=True,
                duration_ms=1.25,
                result=30,
            )

            # 读取日志
            with log_path.open("r", encoding="utf-8") as file:
                line = file.readline()

            record = json.loads(line)

            self.assertEqual(record["tool_name"], "test_add")

            self.assertTrue(record["success"])

            self.assertEqual(record["result"], 30)

            self.assertEqual(record["call_id"], "test_001")


class FakeFunction:
    """模拟 DeepSeek 的 Function"""

    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class FakeToolCall:
    """模拟 DeepSeek 的 ToolCall"""

    def __init__(self, call_id, name, arguments):

        self.id = call_id

        self.type = "function"

        self.function = FakeFunction(name, arguments)

    def model_dump(self, exclude_none=True):

        return {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


class FakeResponse:
    """模拟 DeepSeek 的响应"""

    def __init__(self, content="", tool_calls=None):

        self.content = content

        self.tool_calls = tool_calls or []

    def model_dump(self, exclude_none=True):

        result = {"role": "assistant", "content": self.content}

        if self.tool_calls:
            result["tool_calls"] = [item.model_dump() for item in self.tool_calls]

        return result


class FakeLLM:
    """模拟 DeepSeekClient"""

    def __init__(self):

        self.call_count = 0

    def chat(self, messages, tools):

        self.call_count += 1

        # 第一次：获取销售数据
        if self.call_count == 1:
            return FakeResponse(
                tool_calls=[FakeToolCall("fake_call_001", "get_sales_data", "{}")]
            )

        # 第二次：计算销售汇总
        if self.call_count == 2:
            return FakeResponse(
                tool_calls=[
                    FakeToolCall("fake_call_002", "calculate_sales_summary", "{}")
                ]
            )

        # 第三次：生成最终回答
        return FakeResponse(content="全部产品总销售额为 600000 元。")


class TestScratchpadAgent(unittest.TestCase):
    """测试完整 Agent 执行循环"""

    def test_agent_tool_call_loop(self):

        with tempfile.TemporaryDirectory() as temp_dir:
            # 1. 创建 Fake LLM
            fake_llm = FakeLLM()

            # 2. 创建 Agent
            agent = create_default_agent(
                llm=fake_llm, log_path=(Path(temp_dir) / "agent.jsonl"), max_steps=5
            )

            # 3. 执行任务
            result = agent.solve("请获取销售数据并计算总销售额")

            # 4. 验证最终结果
            self.assertTrue(result["success"])

            self.assertIn("600000", result["answer"])

            # 5. 验证 LLM 调用了三次
            self.assertEqual(fake_llm.call_count, 3)

            # 6. 验证日志
            logs = agent.get_execution_logs()

            tool_logs = [item for item in logs if item["event"] == "tool.call"]

            self.assertEqual(len(tool_logs), 2)

            self.assertTrue(all(item["success"] for item in tool_logs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
