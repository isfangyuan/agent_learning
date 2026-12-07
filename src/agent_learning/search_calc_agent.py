import os  # 读取环境变量（API Key 等）
import math  # 数学运算库（供 calculate 工具使用）
import json  # 解析/序列化 JSON（解析工具参数、构造工具结果）

import requests  # 发起 HTTP 请求，用于联网搜索
from openai import OpenAI  # 官方 OpenAI SDK，用于调用 DeepSeek 大模型
from dotenv import load_dotenv  # 从 .env 文件加载环境变量
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()

load_dotenv()  # 运行前注入 .env 中定义的密钥/配置

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


# ==============================
# 工具层：模型可以调用的具体能力（搜索/计算/单位换算）
# ==============================
# 工具1: 搜索网络
def search_web(query: str, num_results: int = 5) -> str:
    """调用 DuckDuckGo Instant Answer API，返回文本摘要。

    :param query: 搜索关键词
    :param num_results: 最多返回的相关条目数量，默认 5
    :return: 拼接后的搜索结果文本；失败或无关结果时返回提示信息
    """
    try:
        # DuckDuckGo 的即时答案接口，以 JSON 形式返回结构化结果
        url = "https://api.duckduckgo.com/"
        params = {
            "q": query,  # 查询关键词
            "format": "json",  # 返回 JSON 格式（而非 HTML）
            "no_html": 1,  # 清理结果中的 HTML 标签，只保留纯文本
        }
        # 请求接口，超时 10 秒，并解析返回的 JSON
        data = requests.get(url, params=params, timeout=10).json()
        print(f"搜索网络响应: {data}")  # 调试用：打印原始响应

        results = []  # 存放整理后的文本片段

        # 若存在“即时答案”（官方百科式摘要），优先采用并附带来源
        if data.get("AbstractText"):
            results.append(f"即时答案：{data['AbstractText']}")
            if data.get("AbstractURL"):
                results.append(f"来源：{data['AbstractURL']}")
        # 遍历“相关话题”列表，截取前 num_results 条，并跳过列表/无文本项
        for topic in data.get("RelatedTopics", [])[:num_results]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(f"• {topic['Text'][:200]}")  # 每条截断到 200 字符

        # 有结果则拼接换行返回；无结果则提示更换关键词
        if results:
            return "\n".join(results)
        else:
            return "没有找到相关结果，建议更换具体关键词"
    except Exception as e:
        # 网络异常等情况：返回错误描述而非抛出异常
        return f"搜索网络时出错: {str(e)}"


# 工具2: 精确计算(用eval兼顾安全与功能)
def calculate(expression: str) -> str:
    """用受限的 eval 环境执行数学表达式，避免任意代码执行。"""
    try:
        expression = expression.strip()
        safe_dict = {
            "__builtins__": {},  # 禁用所有内置函数
            # 按需添加数学函数
            "sqrt": math.sqrt,
            "pow": math.pow,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "log": math.log,
            "log10": math.log10,
            "log2": math.log2,
            "exp": math.exp,
            "abs": abs,
            "round": round,
            "ceil": math.ceil,
            "floor": math.floor,
            "factorial": math.factorial,
            "pi": math.pi,
            "e": math.e,
            "inf": math.inf,
        }
        result = eval(expression, safe_dict)

        # 格式化输出结果
        if isinstance(result, float):
            if result == int(result):
                return f"{expression} = {int(result)}"
            else:
                return f"{expression} = {result:.6g}"
        else:
            return f"{expression} = {result}"
    except ZeroDivisionError:
        return "计算错误：除数不能为0"
    except OverflowError:
        return "计算错误：结果溢出（数字过大）"
    except Exception as e:
        return f"计算错误：{str(e)}, 请检查表达式是否正确"


# 工具3：单位换算
def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """支持长度/重量/温度/面积四类单位的双向换算。

    :param value: 待换算的数值
    :param from_unit: 源单位（不区分大小写）
    :param to_unit: 目标单位（不区分大小写）
    :return: 换算结果字符串，或提示不支持单位/温度换算的错误信息
    """
    # 换算表：把各单位统一换算到“基准单位”的系数
    # 长度以米、重量以千克、面积以平方米为基准
    conversions = {
        # 长度 (基准单位: 米 meter)
        "m": 1.0,  # 米
        "km": 1000.0,  # 千米
        "cm": 0.01,  # 厘米
        "mm": 0.001,  # 毫米
        "inch": 0.0254,  # 英寸
        "foot": 0.3048,  # 英尺
        "mile": 1609.344,  # 英里
        "yard": 0.9144,  # 码
        # 重量 (基准单位: 千克 kilogram)
        "kg": 1.0,  # 千克
        "g": 0.001,  # 克
        "mg": 0.000001,  # 毫克
        "pound": 0.453592,  # 磅
        "ounce": 0.0283495,  # 盎司
        "ton": 1000.0,  # 吨
        # 面积 (基准单位: 平方米 square meter)
        "m2": 1.0,  # 平方米
        "km2": 1000000.0,  # 平方千米
        "cm2": 0.0001,  # 平方厘米
        "acre": 4046.86,  # 英亩
        "hectare": 10000.0,  # 公顷
    }

    # 统一转为小写，保证用户输入大小写不敏感
    from_unit = from_unit.lower()
    to_unit = to_unit.lower()

    # 温度换算有特定公式，不能套用线性系数表，需单独处理
    if from_unit in ["celsius", "fahrenheit", "kelvin"]:
        if from_unit == "celsius" and to_unit == "fahrenheit":
            result = value * 9 / 5 + 32
        elif from_unit == "fahrenheit" and to_unit == "celsius":
            result = (value - 32) * 5 / 9
        elif from_unit == "celsius" and to_unit == "kelvin":
            result = value + 273.15
        elif from_unit == "kelvin" and to_unit == "celsius":
            result = value - 273.15
        elif from_unit == "fahrenheit" and to_unit == "kelvin":
            result = (value - 32) * 5 / 9 + 273.15
        elif from_unit == "kelvin" and to_unit == "fahrenheit":
            result = (value - 273.15) * 9 / 5 + 32
        else:
            result = value
        return f"{value} {from_unit} = {result:.4g} {to_unit}"

    # 非温度单位：先校验源单位和目标单位是否都受支持
    if from_unit not in conversions or to_unit not in conversions:
        return f"Unsupported unit: {from_unit} or {to_unit}"

    # 通用换算公式：源值 × 源系数 ÷ 目标系数，统一经基准单位转换
    result = value * conversions[from_unit] / conversions[to_unit]
    return f"{value} {from_unit} = {result:.6g} {to_unit}"


# ==============================
# Schema层
# ==============================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": """搜索互联网上的信息，回答用户的问题。
            
            适合用于：
            - 查询最新新闻、事件、价格等实时数据
            - 获取人物、地点、事件的背景信息
            - 查找技术文档和教程

            不适合用于：
            - 数学计算（使用 calculate 工具）
            - 单位换算（使用 unit_converter 工具）
            - 你已经知道答案的问题
            """,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，建议简洁精准。",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "返回结果数量，默认5，最大10",
                        "default": 5,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,  # 禁止额外字段
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": """精确计算数学表达式。

            支持：基本运算（+,-,*,/,**）、数学函数（sqrt/sin/cos/log等）、常量（pi/e）

            不适合：
            - 需要查询的事实（如"光速是多少"）→ 用 search_web
            - 单位换算 → 用 unit_converter
            - 大段文本处理""",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，使用 Python 语法。乘方用 **，不用 ^",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_converter",
            "description": """单位换算，支持长度、重量、温度、面积等常见单位转换。

            适合：m/km/mile、kg/pound、°C/°F 等
            不适合：货币汇率、时区转换""",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "要换算的数值"},
                    "from_unit": {
                        "type": "string",
                        "description": "原始单位，如 m, km, celsius",
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "目标单位，如 mile, pound, fahrenheit",
                    },
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "search_web": search_web,
    "calculate": calculate,
    "unit_converter": unit_converter,
}

# ==============================
# Agent Class
# ==============================


class SearchCalcAgent:
    """搜索与计算型 Agent：维护多轮对话上下文，并通过「对话-调用工具-回传结果」的循环直至给出最终答案。"""

    SYSTEM_PROMPT = """
    你是一个能够搜索和计算的智能助手。
    你有三个工具：search_web（搜索）、calculate（计算）、unit_converter（换算）。

    使用策略：
    - 需要实时数据 → 先 search_web
    - 需要精确计算 → 用 calculate，不要手动算
    - 复杂问题可组合多个工具
    - 给出答案时说明信息来源
    - 简洁准确，重点突出
    """

    def __init__(self):
        """初始化 Agent：以系统提示词作为会话首条消息，并重置工具调用步数计数。"""
        # messages 保存完整对话历史（system / user / assistant / tool 各角色消息）
        self.messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
        self.step_count = 0  # 本轮内累计的工具调用次数，用于日志编号

    def chat(self, user_message: str) -> str:
        """执行一轮智能体对话：反复发送消息给模型，按需执行工具并回传结果，直至模型输出最终答案。

        :param user_message: 用户输入的问题
        :return: 最终的答案文本；若超步数限制则返回提示信息
        """
        self.step_count = 0  # 每轮对话开始时清空步数/工具调用计数
        # 把用户输入追加到对话历史，形成可追踪的完整上下文
        self.messages.append({"role": "user", "content": user_message})

        console.print(f"\n[bold blue]👤 User:[/bold blue] {user_message}\n")

        MAX_STEPS = 8  # 最大迭代次数,防止无限循环
        for step in range(MAX_STEPS):
            response = client.chat.completions.create(
                model="deepseek-flash",
                messages=self.messages,
                tools=TOOLS,
                tool_choice="auto",
                parallel_tool_calls=True,  # 允许模型在一轮输出里，同时发起多个互不依赖的工具调用（并行调用）
            )
            message = response.choices[0].message
            self.messages.append(message)

            # 模型直接给出最终答案 → 结束
            if response.choices[0].finish_reason == "stop":
                console.print(f"\n[bold green]🤖 Agent:[/bold green]")
                console.print(Markdown(message.content))
                return message.content

            # 模型请求工具调用 → 执行并把结果回传
            if response.choices[0].finish_reason == "tool_calls":
                for tool_call in message.tool_calls:
                    self.step_count += 1

                    tool_name = tool_call.function.name
                    tool_args = json.loads(tool_call.function.arguments)

                    tool = TOOL_FUNCTIONS.get(tool_name)
                    if tool:
                        result = tool(**tool_args)
                    else:
                        result = f"Error: unknown tool {tool_name}"

                    self._log_tool_call(tool_name, tool_args, str(result))

                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": str(result),
                        }
                    )

        return "已达到最大步骤数限制，请简化问题重试。"

    def _log_tool_call(self, tool_name: str, args: dict, result: str):
        """记录（打印）一次工具调用的详细信息，便于调试与观察。

        :param tool_name: 被调用的工具名称，如 search_web / calculate
        :param args: 本次调用的参数字典，以 JSON 形式展示
        :param result: 工具返回的结果字符串（超过 300 字符会被截断展示）
        """
        console.print(
            Panel(
                f"[bold]Tool:[/bold] [yellow]{tool_name}[/yellow]\n"  # 工具名称
                f"[bold]Args:[/bold] {json.dumps(args, ensure_ascii=False)}\n"  # 入参（保留中文）
                f"[bold]Result:[/bold] {result[:300]}{'...' if len(result) > 300 else ''}",  # 结果超长时截断并加省略号
                title=f"🔧 Tool Call #{self.step_count}",  # 标题带上当前步数，便于按顺序查看
                border_style="yellow",  # 黄色边框，突出工具调用日志
                expand=False,  # 面板不占满整行，内容紧凑
            )
        )

    def reset(self):
        """Reset the conversation"""
        self.messages = self.messages[:1]


# 测试
def demo():
    """演示 Agent 能力"""
    agent = SearchCalcAgent()

    test_questions = [
        "地球到月球的距离是多少公里？换算成英里又是多少？",
        "如果我每月存2000元，年利率为3%，那么5年后我会拥有多少钱？",
        "Python 3.12有哪些重要的新特性？",
        "1英里等于多少公里？北京到上海的高铁距离大约是多少英里？",
    ]

    for q in test_questions:
        agent.chat(q)
        agent.reset()
        print("\n" + "=" * 60 + "\n")


def interactive():
    """Interactive mode"""
    console.print(
        Panel(
            "[bold]🔍 Search + Calculation Agent[/bold]\n"
            "I can search the internet + perform precise calculations + convert units\n"
            "Type 'quit' to exit, 'reset' to reset the conversation",
            title="Agent Started",
            border_style="green",
        )
    )

    agent = SearchCalcAgent()

    while True:
        user_input = input("\n💬 You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "reset":
            agent.reset()
            console.print("[dim]Conversation reset[/dim]")
            continue

        agent.chat(user_input)


if __name__ == "__main__":
    import sys

    if "--demo" in sys.argv:
        demo()
    else:
        interactive()
