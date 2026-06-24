# 多智能体云客服系统 — 开发者学习指南

## 项目概览

这是一个 **多智能体云客服系统（Multi-Agent Cloud Service System）**，技术栈：

| 层 | 技术 |
|---|---|
| 编排 | LangGraph（状态图 + 多 Agent 路由） |
| LLM | 千问 Qwen-plus（通过 DashScope API） |
| 后端服务 | FastAPI + SSE 流式 |
| 前端 | Vue.js + TypeScript |
| 知识图谱 | Neo4j（Cypher 查询） |
| 向量检索 | Milvus（RAG 文档检索） |
| 短期记忆 | Redis |
| 长期记忆 | Milvus（偏好向量存储） |
| 业务数据 | MySQL |
| 工具协议 | FastMCP（MCP Server 提供给 Agent 调用） |

---

## 推荐学习顺序（7 步）

### 第 1 步：入口 + 配置（建立全局观）

搞清楚"系统怎么启动的"和"依赖了什么外部服务"：

| 文件 | 作用 |
|---|---|
| `agent/main.py` | CLI 入口（交互模式 / 单次查询） |
| `app/app_main.py` | FastAPI Web 入口（`/api/chat` 端点） |
| `agent/config/settings.py` | 全局配置（LLM、Redis、Milvus、Neo4j） |

### 第 2 步：状态 + 图编排（核心骨架）

理解 LangGraph 的 `StateGraph` 怎么把多个 Agent 串起来：

| 文件 | 作用 |
|---|---|
| `agent/core/workflow/state.py` | 全局状态定义 `AgentState` |
| `agent/core/workflow/graph_manager.py` | LangGraph 图搭建（节点 + 边 + 条件路由） |

主链路：`START → orchestrator → {各子Agent} → END`

---

## 第 2 步深度解读

两个文件加起来不到 120 行，但它们是整个系统的**脊柱**。

### `state.py`：13 行定义承载全部数据流

```python
from typing import Annotated, TypedDict, Any, Sequence
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]  # ← 核心魔法
    next_agent: str
    user_id: str
    session_id: str
    memory_context: str
    metadata: dict[str, Any]
```

**为什么用 `TypedDict` 而不是 `dataclass` 或 `pydantic BaseModel`？**

LangGraph 要求状态必须是 dict-like 的。`TypedDict` 在运行时就是普通 `dict`，但给了类型提示。可以把它想象成"给 dict 加了类型标注"。如果换成 `BaseModel`，LangGraph 内部的状态更新逻辑会失效——因为它依赖 `dict.update()` 语义。

**`Annotated[Sequence[BaseMessage], operator.add]` — 这 4 个词是整个系统的灵魂**

```
Annotated[
    Sequence[BaseMessage],   ← 类型：消息序列
    operator.add             ← reducer：用 + 来合并
]
```

LangGraph 每个节点执行完返回一个**部分状态**，比如 `{"next_agent": "billing_agent"}`。LangGraph 需要把这个部分状态**合并**到全局状态：

| 字段 | 旧值 | 节点返回 | 合并方式 | 新值 |
|---|---|---|---|---|
| `next_agent` | `""` | `"billing_agent"` | **覆盖（默认）** | `"billing_agent"` |
| `messages` | `[msg1]` | `[msg2]` | **`operator.add`（拼接）** | `[msg1, msg2]` |
| `user_id` | `"user_1001"` | （没返回） | **不动** | `"user_1001"` |

这就是 `Annotated` 的威力：可以为每个字段指定不同的 reducer 策略。`messages` 用 `operator.add`（即 `list1 + list2`，追加而非覆盖），其余字段默认覆盖。如果不写这个 `Annotated`，LangGraph 会用默认覆盖策略——每次节点返回 `{"messages": [new_msg]}` 就会**丢掉**之前所有消息。

#### 完整的状态流动画

用户问"帮我查订单，然后看看怎么省钱"为例：

```
START (初始状态)
┌────────────────────────────────────────┐
│ messages:     [("user", "查订单+省钱")]  │
│ next_agent:   ""                        │
│ memory_context: "用户偏好: ECS产品..."    │
│ metadata:     {}                        │
└────────────────────────────────────────┘
         │
         ▼  Orchestrator 执行
         │  → 返回 {"next_agent": "billing_agent",
         │          "metadata": {"is_finops_workflow": True}}
         │
         ▼  合并后状态：
┌────────────────────────────────────────┐
│ messages:     [("user", "查订单+省钱")]  │  ← 没变
│ next_agent:   "billing_agent"           │  ← 覆盖
│ metadata:     {"is_finops_workflow": True}│ ← 覆盖
└────────────────────────────────────────┘
         │
         ▼  BillingAgent 执行
         │  → 返回 {"messages": [AIMessage("实例: i-bp1abc, i-bp2def")]}
         │
         ▼  合并后状态（operator.add 触发追加！）：
┌────────────────────────────────────────┐
│ messages:     [("user", "查订单+省钱"),   │  ← 追加了！
│                AIMessage("实例列表...")]   │
│ next_agent:   "billing_agent"           │   ← 没变
│ metadata:     {"is_finops_workflow": True}│ ← 没变
└────────────────────────────────────────┘
         │
         ▼  _billing_post_condition 判断：
         │  metadata.is_finops_workflow == True → "finops_agent"
         │
         ▼  FinOpsAgent 执行
         │  → 返回 {"messages": [AIMessage("建议降配...")], "next_agent": ""}
         │
         ▼  最终状态：
┌────────────────────────────────────────┐
│ messages:     [("user", "查订单+省钱"),   │  ← 3条消息
│                AIMessage("实例列表..."),   │
│                AIMessage("建议降配...")]   │
│ next_agent:   ""                        │
└────────────────────────────────────────┘
```

#### `AgentOutput`（第 26-30 行）— 预留的"规范文档"

```python
class AgentOutput(TypedDict):
    response: str
    tool_calls: list[dict[str, Any]]
    metadata: dict[str, Any]
```

这个类型定义了但项目里没有直接用。它更像是一份"规范文档"：如果你要扩展系统，Agent 的输出应该长这样。实际代码里 Agent 返回的是 `{"messages": [AIMessage(...)]}`，不是这个格式。**这是典型的"设计先于实现"的痕迹**——作者先规划了输出格式，后来发现 LangGraph 的 `create_react_agent` 不按这个格式返回，就搁置了。

---

### `graph_manager.py`：图的三种边 + 编译

LangGraph 的图由三个要素组成：

```
节点 (Node)  →  你写的 Python 函数/对象（接受 state，返回部分 state）
边   (Edge)   →  无条件路由：A 执行完一定走 B
条件边 (Cond) →  有条件路由：根据 state 内容决定下一步
```

`build_graph()` 就干了三件事：**加节点 → 加边 → 编译**。

#### Step 1：初始化所有 Agent（第 23-29 行）

```python
def __init__(self):
    self.orchestrator = OrchestratorAgent()
    self.product_node = ProductAgentNode()
    self.billing_node = BillingAgentNode()
    self.promotion_node = PromotionAgentNode()
    self.recommendation_node = RecommendationAgent()
    self.finops_node = FinOpsAgentNode()
```

**每个 Agent 都在 `__init__` 里实例化一次然后复用。** 这意味着整个系统生命周期内只有一套 Agent 实例。每个 Agent 的 `__init__` 内部都做了加载 `.env`、初始化 LLM 客户端、准备工具列表等重操作——只做一次，后续每次请求直接调 `__call__`。

#### Step 2：添加 7 个节点（第 50-55 行）

```python
builder = StateGraph(AgentState)  # 声明：这个图用 AgentState 做状态

builder.add_node("orchestrator",      self.orchestrator.route)     # 注意：是 .route 方法
builder.add_node("product_agent",     self.product_node)           # 注意：是对象本身
builder.add_node("billing_agent",     self.billing_node)
builder.add_node("promotion_agent",   self.promotion_node)
builder.add_node("recommendation_agent", self.recommendation_node)
builder.add_node("finops_agent",      self.finops_node)
```

**关键细节**：Orchestrator 传的是 `self.orchestrator.route`（方法），其他传的是对象本身（因为有 `__call__`）。这揭示了两种节点实现模式：

| 节点 | 传给 add_node 的 | 调用方式 |
|---|---|---|
| Orchestrator | `orchestrator.route` 方法 | `await route(state) → dict` |
| 5 个子Agent | Agent 对象本身 | `await agent(state) → dict` |

LangGraph 对这两种都接受——它只关心你传的东西能不能 `(state) → dict`。

#### Step 3：普通边（第 57-58 行）

```python
builder.add_edge(START, "orchestrator")
```

`START` 是 LangGraph 的特殊标记。系统里**唯一一条普通边**——无条件、无分支，每个请求进来第一站必然是 Orchestrator。

#### Step 4：条件边 — Orchestrator 之后的分流（第 60-70 行）

```python
builder.add_conditional_edges(
    "orchestrator",              # 从哪个节点出发
    self._route_condition,       # 用哪个函数决定走向
    {
        "product_agent": "product_agent",
        "billing_agent": "billing_agent",
        "promotion_agent": "promotion_agent",
        "recommendation_agent": "recommendation_agent"
    }                            # 返回值 → 目标节点的映射表
)
```

工作原理：Orchestrator 执行完 → LangGraph 调 `_route_condition(state)` → 返回值（如 `"billing_agent"`）→ 查映射表 → 找到目标节点 → 执行。

`_route_condition` 本身极其简单：
```python
def _route_condition(self, state: AgentState) -> str:
    return state.get("next_agent", "product_agent")
```

因为决策逻辑已经在 Orchestrator 内部完成了。Orchestrator 把结果写在 `state["next_agent"]`，`_route_condition` 只是读取它。这是重要的架构模式：**决策和执行分离**。Orchestrator 做决策（分析意图），`_route_condition` 做路由（读决策结果）。如果哪天想加新路由逻辑（比如基于用户偏好的路由），改 Orchestrator 就好，`_route_condition` 不用动。

#### Step 5：最关键的设计 — FinOps 两阶段接力（第 73-81 行）

```python
builder.add_conditional_edges(
    "billing_agent",
    self._billing_post_condition,
    {
        "finops_agent": "finops_agent",
        END: END
    }
)
```

这条边定义了系统中**唯一的多跳流程：Billing → FinOps**。

```python
def _billing_post_condition(self, state: AgentState) -> str:
    if state.get("metadata", {}).get("is_finops_workflow"):
        return "finops_agent"    # → 继续到 FinOps
    return END                   # → 普通账单查询直接结束
```

**为什么要"Billing → FinOps"而不是直接到 FinOps？** 因为 FinOps 需要实例数据：

```
用户说"帮我省钱"
  → Orchestrator 识别为 FinOps → 设置 is_finops_workflow=True → 路由到 Billing
  → Billing 查实例列表（拿到 instance_id）    ← 必须第一步！
  → Billing 结束 → _billing_post_condition → "finops_agent"
  → FinOps 从消息历史中拿 instance_id → analyze_instance_usage → 降配建议
```

**metadata 在这里扮演了"全局信号"的角色**——在 Orchestrator 里被设置，在 `_billing_post_condition` 里被读取，跨越了 2 个节点。

#### Step 6：终结边 + 编译（第 83-89 行）

```python
builder.add_edge("product_agent", END)
builder.add_edge("promotion_agent", END)
builder.add_edge("recommendation_agent", END)
builder.add_edge("finops_agent", END)

return builder.compile()
```

4 条直接到 END 的边。`compile()` 把节点和边编译成可执行图，内部做三件事：
1. 验证图的合法性（无死循环、无孤立节点）
2. 绑定状态更新逻辑（包括 `operator.add` reducer）
3. 返回可调用 `ainvoke(state)` 的可执行对象

---

### 把图"跑起来"：`test_graph()` 的执行过程

`graph_manager.py` 底部有一个 `test_graph()` 函数，是理解系统运行的最佳入口。

**第一轮：产品咨询**

```python
state = {"messages": [("user", "什么是VPC？")], ...}
result = await graph.ainvoke(state)
```

`graph.ainvoke(state)` 内部分 4 步：

```
① START → orchestrator
   Orchestrator.route(state) 被调用
   → LLM 分析 "什么是VPC" → 判断为 product → 返回 {"next_agent": "product_agent"}
   → 状态更新：next_agent = "product_agent"

② orchestrator → _route_condition(state) → "product_agent"
   → 路由到 product_agent 节点

③ product_agent(state) 被调用
   → 内部 create_react_agent 执行 ReAct 循环
   → LLM 可能调用 query_vector_db("什么是VPC")
   → 也可能调用 query_knowledge_graph("VPC架构")
   → 最终生成 AIMessage("VPC是专有网络...")
   → 返回 {"messages": [AIMessage("VPC是专有网络...")]}
   → 状态更新：messages = [原消息, AIMessage]（operator.add 追加）

④ product_agent → END
   → 图执行结束，返回最终 state
```

**第二轮：账单查询（复用 state）**

```python
state["messages"] = result["messages"]          # 保留历史
state["messages"].append(("user", "帮我查实例"))  # 追加新问题
result = await graph.ainvoke(state)              # 再次执行！
```

这次执行时 `messages` 里已经有 3 条消息了（user问VPC + AI答VPC + user问实例）。Orchestrator 基于最新一条用户消息做路由判断 → `"billing_agent"` → BillingAgent 执行 → END。

**state 就是"上下文容器"**——每轮对话后保留，下一轮继续往里追加。

### 完整流程图

```
                     graph.ainvoke(state)
                           │
                    ┌──────▼──────┐
                    │    START     │
                    └──────┬──────┘
                           │ add_edge(START, "orchestrator")
                    ┌──────▼──────┐
                    │ orchestrator │  self.orchestrator.route(state)
                    │  (LLM决策)    │  → 返回 {"next_agent": "xxx"}
                    └──────┬──────┘
                           │ add_conditional_edges → _route_condition(state)
              ┌────────────┼────────────┬────────────┐
              ▼            ▼            ▼            ▼
    ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
    │ product  │  │ billing  │  │promotion │  │recommend │
    │  RAG检索  │  │ MCP查订单 │  │ MCP营销  │  │ 混合推荐  │
    └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
         │              │              │              │
         │    ┌─────────▼──────────┐   │              │
         │    │_billing_post_cond  │   │              │
         │    │ is_finops?         │   │              │
         │    └──┬────────────┬───┘   │              │
         │       ▼ YES        ▼ NO    │              │
         │  ┌──────────┐      │       │              │
         │  │ finops   │      │       │              │
         │  │ 成本分析  │      │       │              │
         │  └────┬─────┘      │       │              │
         │       │            │       │              │
         ▼◄──────┴────────────┴───────┴──────────────┘
    ┌──────┐
    │ END  │
    └──────┘
```

### 第二步核心心智模型

```
┌──────────────────────────────────────────────────┐
│                                                  │
│   AgentState = 共享内存黑板                        │
│                                                  │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│   │ Orch     │───→│ Billing  │───→│ FinOps   │  │
│   │ (写黑板)  │    │ (读+写)   │    │ (只读)    │  │
│   └──────────┘    └──────────┘    └──────────┘  │
│        │                │               │        │
│   next_agent      messages         messages      │
│   metadata        (operator.add)   next_agent    │
│                                                  │
│   LangGraph 负责：                                │
│   - 按图的结构依次调用节点                            │
│   - 按 reducer 规则合并返回值到黑板                   │
│   - 按条件边决定下一个节点                            │
└──────────────────────────────────────────────────┘
```

把 `AgentState` 想象成黑板，每个 Agent 在黑板上读和写。LangGraph 就是那个"按顺序叫人上来写黑板"的主持人。

---

### 第 3 步：路由 Agent（流量分发）

| 文件 | 作用 |
|---|---|
| `agent/agents/orchestrator.py` | Orchestrator/Router：分析用户意图，决定走哪个子 Agent |

---

## 第 3 步深度解读

### Orchestrator 在系统中的位置

回顾第 2 步学到的图结构：

```
START → orchestrator → _route_condition → {product|billing|promotion|recommendation} → END
```

Orchestrator 是进入图后的**第一个节点**，所有用户消息都先经过它。它只做一件事：**看用户说了什么，决定交给哪个子 Agent 处理**。它自己不回答用户问题，只负责"指路"。

现实世界类比：银行大堂经理——客户进门问"我要取钱" → 指到柜台，"我要开户" → 指到理财室。大堂经理自己不办业务，但必须准确判断每个客户该去哪。

---

### `orchestrator.py` 逐段解读

整个文件只有 97 行，分为两部分：`__init__`（初始化 LLM）和 `route`（核心路由逻辑）。

#### 第 1 部分：`__init__` — 初始化 LLM 决策引擎

```python
class OrchestratorAgent:
    def __init__(self):
        dotenv_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
        load_dotenv(dotenv_path)

        self.llm = ChatOpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            model=os.getenv("MODEL", "qwen-plus"),
            base_url=os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
            temperature=0.1,
        )
```

Orchestrator 在 `__init__` 里自己读 `.env`，而不是从 `settings.py` 拿配置。设计意图是让 `OrchestratorAgent` **可以独立测试**——不依赖全局 Settings 单例，自给自足。

##### `temperature=0.1` — 路由决策为什么需要低温度？

```
temperature 的物理含义：
  0.0 → 每次对同一个问题几乎给出完全相同的输出（最确定）
  1.0 → 输出高度随机，带创造性
```

路由决策**不能要创造性**。用户问"查一下我的实例"，Orchestrator 必须稳定输出 `billing_agent`，不能偶尔输出 `product_agent`。用 `0.1` 而不是 `0.0`，是因为有些 LLM 在 `temperature=0` 时会出现退化行为（重复输出），留 `0.1` 是经验最佳实践。

---

#### 第 2 部分：`route` 方法 — 5 个步骤完成路由

##### Step A：提取最新用户消息

```python
messages = state.get("messages", [])
if not messages:
    last_message = ""
else:
    last_msg_obj = messages[-1]
    if isinstance(last_msg_obj, tuple):
        last_message = last_msg_obj[1]
    elif hasattr(last_msg_obj, "content"):
        last_message = last_msg_obj.content
    else:
        last_message = str(last_msg_obj)
```

**这段代码处理了 LangGraph 内部的消息格式多样性**。

回忆第 2 步学到的：`messages` 字段用 `operator.add` 做 reducer，子 Agent 会往里面追加 `AIMessage`。但在初始状态里，消息可能是 `("user", "什么是VPC？")` 这样的 tuple。

所以消息在黑板上以三种形式存在：

```
情形 1: ("user", "什么是VPC？")        ← 初始状态的 tuple
情形 2: HumanMessage(content="查实例")  ← 对话中追加的 LangChain 消息
情形 3: AIMessage(content="VPC是...")   ← AI 回复的消息
```

`isinstance` 的三段判断就是为了**统一提取消息文本**，不管它是什么类型：

```
is tuple?         → 取 [1]（消息文本是第 2 个元素）
has content attr? → 取 .content（HumanMessage / AIMessage）
都不是？           → str() 兜底
```

**为什么只取 `messages[-1]`（最后一条）？** 因为 Orchestrator 只需要根据**当前这一轮**用户说了什么来路由，不需要关心之前的对话。之前的对话通过 `memory_context` 注入。

##### Step B：注入记忆上下文

```python
memory_context = state.get("memory_context", "")
```

这短短一行背后是整个 Memory 系统的工作。在第 6 步之前可以先理解为：**系统把用户之前说过的话、偏好、习惯等提炼成一段文本**，注入到 system_prompt 里。

例如用户之前问过"我是做电商的"，`memory_context` 可能是 `"用户行业: 电商, 偏好产品: ECS"`。这样即使当前消息是"有什么推荐？"，Orchestrator 也能结合上下文做出更准确的判断。

##### Step C：构造分类 Prompt — Orchestrator 的核心智力来源

```python
system_prompt = f"""你是一个智能客服系统的总路由（Orchestrator）。
你的任务是根据用户的提问，决定将问题分发给哪个专业的 Agent 处理。

当前可用的子 Agent 有：
1. "product_agent" : 负责云产品介绍、资源规格说明...
2. "billing_agent" : 负责查询用户个人的云资源实例状态...
3. "promotion_agent" : 负责营销类需求...
4. "recommendation_agent" : 负责云产品选型与推荐...
5. "finops_agent_trigger" : 当用户表达降本增效意图时选择此项。

路由细则（高优先级）：
- 用户问"某业务场景该选哪个实例" → product_agent
- 深度调研报告 → deep_research_agent（注意：图里实际没有这个节点！）
- "推荐商品/选型建议" → recommendation_agent

【背景记忆】：{memory_context}

请仅输出你要路由到的名称...如果你无法判断，默认输出 product_agent。
"""
```

**关键发现：5 个目标 + 1 个幽灵 Agent**

prompt 里提到了 5 个 Agent，但第 2 步的图里只有 4 个条件边：

```python
builder.add_conditional_edges("orchestrator", self._route_condition, {
    "product_agent": "product_agent",       # ← 有
    "billing_agent": "billing_agent",       # ← 有
    "promotion_agent": "promotion_agent",   # ← 有
    "recommendation_agent": "recommendation_agent",  # ← 有
    # finops_agent 不在条件边里！          # ← 没有！
})
```

**FinOps Agent 不在 Orchestrator 的条件边里！** 这个设计是理解整个系统的关键。

**"finops_agent_trigger" 的特殊命名**：prompt 里写的是带 `_trigger` 后缀的名字，而不是 `"finops_agent"`。这是一个**设计信号**——它在告诉未来的维护者"LLM 可以选择这个，但实际不会直接走到这个节点"。

**为什么 FinOps 不走直接路由？** 因为 FinOps 需要 Billing 先查出实例数据，这在 Orchestrator 阶段还没有。所以 Orchestrator 巧妙地"绕路"——先路由到 Billing，由 Billing 完成后再通过条件边接力到 FinOps。

##### Step D：调用 LLM 做意图分类

```python
response = await self.llm.ainvoke([
    SystemMessage(content=system_prompt),
    HumanMessage(content=last_message)
])
```

两类消息拼成一次 LLM 调用：

| 消息类型 | 内容 | 作用 |
|---|---|---|
| `SystemMessage` | 大段 prompt（角色 + 规则 + 记忆上下文） | 设定角色和路由规则 |
| `HumanMessage` | 用户当前说的话 | 待分类的输入 |

LLM 会输出类似 `"billing_agent"` 或 `"product_agent"` 这样的纯文本。用 `ainvoke`（异步）而不是 `invoke`，因为整个 LangGraph 图是异步执行的，每个节点也必须是异步的。

##### Step E：解析路由决策 + 元数据标记（最精彩的部分）

```python
decision = response.content.strip().lower()

if "finops" in decision:
    next_node = "billing_agent"           # ← 关键：不是 "finops_agent"！
    state["metadata"]["is_finops_workflow"] = True
elif "billing" in decision:
    next_node = "billing_agent"
    state["metadata"]["is_finops_workflow"] = False
elif "promotion" in decision:
    next_node = "promotion_agent"
elif "recommendation" in decision:
    next_node = "recommendation_agent"
else:
    next_node = "product_agent"           # ← 默认兜底

return {"next_agent": next_node, "metadata": state.get("metadata", {})}
```

**FinOps 的路由逻辑是这个文件的精华**：

```
用户说"帮我省钱"
  → LLM 输出 "finops_agent_trigger"
  → 代码检测到 "finops" 关键词（注意是模糊匹配，不是精确匹配）
  → next_node 设为 "billing_agent"（不是 finops_agent！）
  → metadata["is_finops_workflow"] = True（插一面旗子）
```

这就是第 2 步里 `_billing_post_condition` 能够工作的原因——Orchestrator 插了一面旗，Billing 执行完后检查这面旗，决定要不要接力给 FinOps。

**为什么用 `"finops" in decision` 而不是 `=="finops_agent_trigger"` 精确匹配？** 因为 LLM 输出不可控——可能会输出 `"finops_agent_trigger"`、`"finops_agent"`、甚至 `"FIN OPS agent"`。用模糊匹配做兜底，更健壮。

#### 完整路由决策表

| 用户说了什么 | LLM 输出 | `next_node` | `is_finops_workflow` | 实际执行路径 |
|---|---|---|---|---|
| "什么是VPC" | `product_agent` | `product_agent` | (不变) | Orch → Product → END |
| "帮我查实例" | `billing_agent` | `billing_agent` | `False` | Orch → Billing → END |
| "帮我省钱/降本" | `finops_agent_trigger` | `billing_agent` | `True` | Orch → Billing → **FinOps** → END |
| "推荐一台服务器" | `recommendation_agent` | `recommendation_agent` | (不变) | Orch → Recommend → END |
| "推广产品" | `promotion_agent` | `promotion_agent` | (不变) | Orch → Promotion → END |
| "今天天气怎么样" | (随机输出) | `product_agent` | (不变) | Orch → Product → END (兜底) |

---

### 串起来：Orchestrator + graph_manager 的协作全景

把第 2 步的图结构 + 第 3 步的路由逻辑拼在一起，看一趟完整的 FinOps 请求：

```
① 用户输入："帮我省点钱，云服务器太贵了"
         │
② graph.ainvoke(state) 启动
         │
    ┌────▼────┐
    │  START  │
    └────┬────┘
         │ add_edge(START, "orchestrator")
    ┌────▼────────────┐
    │  Orchestrator   │
    │  .route(state)  │
    │                 │
    │ ① 提取最新消息: "帮我省点钱..."        │
    │ ② 拼接 system_prompt + 记忆上下文     │
    │ ③ LLM 分析 → "finops_agent_trigger" │
    │ ④ 解析: "finops" in decision →      │
    │    next_node = "billing_agent"       │
    │    metadata.is_finops_workflow = True│
    │ ⑤ 返回 {"next_agent": "billing_agent",│
    │         "metadata": {is_finops: True}}│
    └────┬────────────┘
         │ add_conditional_edges → _route_condition(state)
         │ _route_condition 读 state["next_agent"] → "billing_agent"
         │ 映射表: "billing_agent" → "billing_agent" 节点
    ┌────▼──────────┐
    │  BillingAgent │  ← 查询实例列表
    │  执行中...     │     拿到 instance_id
    └────┬──────────┘
         │ add_conditional_edges → _billing_post_condition(state)
         │ 检查: metadata.is_finops_workflow == True?
         │ → True → 返回 "finops_agent"
    ┌────▼──────────┐
    │  FinOpsAgent  │  ← 拿 instance_id 做成本分析
    │  执行中...     │     生成降配建议
    └────┬──────────┘
         │ add_edge("finops_agent", END)
    ┌────▼──┐
    │  END  │
    └───────┘
```

---

### 第 3 步核心心智模型

用一句话总结 Orchestrator：

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│  Orchestrator = Prompt工程 + 关键词匹配 + 元数据标记     │
│                                                         │
│  Prompt 工程 → 告诉 LLM 有哪些 Agent、各自干什么         │
│  关键词匹配 → 把 LLM 输出映射到实际 graph 节点           │
│  元数据标记 → 插旗子，让下游节点知道走不走接力流程       │
│                                                         │
│  Orchestrator 自己不回答用户问题，只决定"谁"来回答       │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**三个关键技术决策**：

1. **决策与执行分离**：Orchestrator 做分类（把结果写在 `next_agent`），`_route_condition` 只读结果。这让你可以单独测试路由逻辑，也可以随时替换分类策略（甚至可以不靠 LLM，用正则规则）。

2. **FinOps 的"曲线救国"路由**：因为 FinOps 依赖 Billing 的实例数据，所以路由到 Billing 而不是直接到 FinOps。`metadata.is_finops_workflow` 是跨节点的通信协议——Orchestrator 写给 Billing 看，Billing 写给 FinOps 看。

3. **默认兜底到 product_agent**：如果 LLM 输出异常（幻觉、乱码、随机输出），用户的问题至少会被 product_agent 处理，不会报错中断。这是一种**优雅降级（Graceful Degradation）**策略——宁可回答得不太准，也不能让用户看到错误。

---

### 动手实验（加深理解）

**实验 1**：在 `orchestrator.py` 的 `route` 方法里，`decision = response.content.strip().lower()` 之后添加调试输出：

```python
print(f"🔍 LLM 原始输出: {response.content}")
print(f"🔍 处理后决策: {decision}")
print(f"🔍 最终路由: {next_node}")
```

然后跑 `graph_manager.py` 里的 `test_graph()`，观察 LLM 对各种问题的原始输出。

**实验 2**：改 prompt 里的路由细则，把某个场景从 `product_agent` 改到 `recommendation_agent`，看系统行为怎么变。例如加一行 `"推荐类问题" → recommendation_agent`。

**实验 3（思考题）**：如果要新增一个 `security_agent`（安全合规咨询），需要在哪些文件里各改什么？

<details>
<summary>点击查看答案</summary>

1. `orchestrator.py` — system_prompt 新增 Agent 描述 + `route` 方法的 if-elif 链新增分支
2. `graph_manager.py` — `add_node("security_agent", ...)` + `add_conditional_edges` 映射表加条目 + `add_edge("security_agent", END)`

</details>

### 第 4 步：工具层（Agent 的手和脚）

| 文件 | 作用 |
|---|---|
| `agent/tools/vector_tool.py` | `query_vector_db`：Milvus 向量语义检索（RAG） |
| `agent/tools/graph_tool.py` | `query_knowledge_graph`：Neo4j 知识图谱查询（Cypher） |
| `agent/mcp_servers/cloud_platform_server.py` | FastMCP Server：提供 MySQL 数据查询 + 营销推广工具 |

两种工具接入方式：
- `vector_tool` 和 `graph_tool` 是 **函数式工具**（`@tool` 装饰器），直接被 Agent 调用
- `cloud_platform_server.py` 是 **MCP 协议工具**（FastMCP），通过 `MultiServerMCPClient` 被远程调用

---

## 第 4 步深度解读

### 什么是"工具"？

回顾第 3 步，Orchestrator 只负责"指路"。子 Agent 被路由到之后，必须**动手做事**。工具就是 Agent 的手和脚。

现实世界类比：

| | 人 | Agent |
|---|---|---|
| 大脑 | 做决策"我要查订单" | LLM 推理"应该调用 query_user_orders" |
| 手脚 | 打开电脑、登录系统、搜索 | **工具（Tool）** 真正执行操作 |
| 眼睛 | 看屏幕上的结果 | 工具返回的结果被 LLM 阅读 |

没有工具的 LLM 只能凭训练数据回答，**有工具的 LLM 能实时查询数据库、调用 API、操作真实系统**。

---

### 这个项目的两种工具模式

```
┌─────────────────────────────────────────────────────────┐
│                                                         │
│  模式A: @tool 装饰器 (函数式)                             │
│  ┌──────────┐   直接调用    ┌──────────────────┐        │
│  │  Agent   │─────────────→│ query_vector_db   │        │
│  │ 进程     │              │ query_knowledge_graph│      │
│  └──────────┘              └──────────────────┘        │
│  同一个 Python 进程内，直接 import → 直接调用             │
│                                                         │
│  ───────────────────────────────────────────────        │
│                                                         │
│  模式B: FastMCP 协议 (进程间通信)                         │
│  ┌──────────┐   stdio管道    ┌──────────────────┐      │
│  │  Agent   │──────────────→│ MCP Server 进程   │      │
│  │ 进程     │              │ 7 个工具注册        │      │
│  └──────────┘              └──────────────────┘      │
│  两个独立的 Python 进程，通过标准输入/输出通信            │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

### 模式 A：`@tool` 装饰器 —— 即插即用

`vector_tool.py` 和 `graph_tool.py` 都用这种模式。它是 LangChain 最原生的工具定义方式。

#### ProductAgent 怎么用它们

```python
from tools.vector_tool import query_vector_db
from tools.graph_tool import query_knowledge_graph

self.tools = [query_vector_db, query_knowledge_graph]
```

`import` 进来 → 放进工具列表 → `create_react_agent` 就把它们注入给 LLM 了。

#### `@tool` 装饰器做了什么？

```python
@tool
def query_vector_db(query: str) -> str:
    """
    通过语义搜索查询云产品的说明文档（RAG）。
    当用户询问大段的概念、操作步骤、详细规则时，使用此工具。
    """
    # ... 实现代码 ...
```

`@tool` 装饰器做了三件事：

| 做的事 | 效果 |
|---|---|
| 把函数的 **docstring** 转成工具描述 | LLM 看到描述后决定"该不该调用这个工具" |
| 把函数的 **参数签名** 转成工具参数 schema | LLM 知道调用时必须传 `query` 参数 |
| 包装成一个 `BaseTool` 对象 | LangChain / LangGraph 能识别并注入到 Agent |

这就是 @tool 的全部魔法：它让一个普通 Python 函数变成了 LLM 能"看懂"并"决定调用"的东西。

---

#### vector_tool.py 设计亮点

##### ① 单例模式

```python
_milvus_instance = None

def _get_milvus_store():
    global _milvus_instance
    if _milvus_instance is not None:
        return _milvus_instance
    # ... 初始化 Milvus 连接 ...
    _milvus_instance = Milvus(...)
    return _milvus_instance
```

**为什么需要单例？** Milvus 连接初始化很重（加载嵌入模型、建立 gRPC 连接）。如果每次调 `query_vector_db` 都重新初始化，性能会极差。单例确保整个 Agent 生命周期只初始化一次。

##### ② 兼容性补丁

```python
original_fetch = connections._fetch_handler
def patched_fetch(alias):
    try:
        return original_fetch(alias)
    except Exception:
        # ... 新版本 fallback ...
        raise
connections._fetch_handler = patched_fetch
```

这是 monkey-patching：项目用的 `pymilvus 2.6.x` 和 `langchain-milvus 0.3.x` 有不兼容的内部 API 变化。patch 在连接失败时尝试新版本的 API。**这种"热修复"是 Python 生态里很实用的工程技巧**。

##### ③ 核心检索逻辑

```python
results = store.similarity_search_with_score(query, k=3)
```

只用了 3 行代码就完成了语义检索：Milvus 把 query 转成向量 → 找最相似的 3 个文档 → 返回 `(Document, similarity_score)` 列表 → 格式化后返回给 LLM。

---

#### graph_tool.py 设计亮点

##### ① LLM 生成 Cypher

```python
_graph_chain_instance = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    cypher_prompt=cypher_prompt,
    allow_dangerous_requests=True,  # ← 允许执行 LLM 生成的 Cypher
)
```

`GraphCypherQAChain` 是这个工具的核心引擎。它的工作原理：

```
用户问题 "ecs.g8a.4xlarge 能挂载几块网卡？"
    │
    ▼  LLM 用 cypher_prompt + schema 生成 Cypher 查询
    │
    ▼  生成的 Cypher：
    │  MATCH (i:InstanceType {id: "ecs.g8a.4xlarge"})
    │  -[:HAS_NETWORK]-> (n:NetworkConfig)
    │  RETURN n.max_eni_count
    │
    ▼  Neo4j 执行 → 返回结果：最大网卡数: 8
    │
    ▼  注入到 LLM 最终回答
    "ecs.g8a.4xlarge 最多可挂载 8 块弹性网卡"
```

**关键参数 `allow_dangerous_requests=True`**：这个参数字面上的意思是"允许危险的请求"——因为 LLM 生成的 Cypher 可能有语法错误甚至恶意操作。没有这个参数，整个链会拒绝执行。项目用 `cypher_prompt` 里的约束规则来降低风险。

##### ② 降级策略：关键词兜底

```python
try:
    chain = _get_graph_chain()
    result = chain.invoke({"query": query})
    return result.get('result', ...)
except Exception as e:
    fallback_result = _fallback_graph_keyword_search(query)  # ← 降级！
    return ...
```

`_fallback_graph_keyword_search` 是一个纯 Python 实现的关键词搜索——不依赖 LLM 生成 Cypher，而是直接用 `CONTAINS` 匹配节点和关系。当 LLM 生成 Cypher 失败时（比如 schema 里没有对应的标签），自动降级为关键词搜索。

这是一种**双保险设计**：

```
LLM 生成 Cypher → 执行成功 → 返回精确结果
    ↓ 失败
关键词搜索 → 返回模糊结果（至少不空手而归）
```

---

### 模式 B：FastMCP 协议 —— 进程级工具

`cloud_platform_server.py` 用了一种完全不同方式：**MCP（Model Context Protocol）**。

#### 为什么不用 @tool 而要搞 MCP？

| | @tool 模式 | MCP 模式 |
|---|---|---|
| 工具定义 | Python 函数 | `@mcp.tool()` 注册的 MCP 工具 |
| 执行位置 | **和 Agent 同一进程** | **独立进程**，通过 stdio 通信 |
| 工具发现 | `import` 直接拿到 | 通过 `get_tools()` 远程发现 |
| 资源共享 | 共享内存 | 完全隔离 |
| 重启影响 | Agent 重启 = 工具重启 | 独立进程，互不影响 |

MCP 最大的优势是**解耦**：MCP Server 可以独立开发、独立部署、独立重启。`cloud_platform_server.py` 甚至可以单独跑：

```bash
python -m mcp_servers.cloud_platform_server  # ← 独立进程，不依赖 Agent
```

#### MCP Server 内部：7 个工具

```python
mcp = FastMCP("CloudPlatformMCPServer")

@mcp.tool()  # 营销类
def get_promotable_products()       # 获取可推广产品列表
def search_product_catalog(keyword) # 模糊搜索产品
def get_promotion_materials(...)    # 获取推广素材+返佣链接
def generate_ai_poster(prompt)      # AI 生成推广海报
def get_promotion_materials(...)    # （另一个重载版本）

@mcp.tool()  # 业务数据类
def query_user_orders(user_id)      # 查询用户订单（MySQL）
def query_user_instances(user_id)   # 查询用户实例（MySQL）
def analyze_instance_usage(...)     # 查询实例监控指标（MySQL）
```

`@mcp.tool()` 和 LangChain 的 `@tool` 是**不同框架的装饰器**，但做的事一样：把函数注册为可被 Agent 调用的工具。区别在于 `@mcp.tool()` 注册后在 FastMCP 的 stdio 协议上暴露，`@tool` 注册后在 LangChain 的工具列表里暴露。

#### Agent 端怎么连接 MCP Server？

```python
client = MultiServerMCPClient(
    connections=self.servers_config.get("mcpServers", {}),
    tool_interceptors=[UserIdInjector()]
)
all_tools = await client.get_tools()             # ← 发现所有工具
allowed_tool_names = {"query_user_orders", "query_user_instances"}
tools = [tool for tool in all_tools if tool.name in allowed_tool_names]
```

连接配置文件 `mcp_servers.json`：

```json
{
  "mcpServers": {
    "cloud_billing": {
      "command": "python",
      "args": ["-m", "mcp_servers.cloud_platform_server"],
      "cwd": "agent",
      "transport": "stdio"         ← 通过标准输入/输出通信
    }
  }
}
```

`MultiServerMCPClient` 读到这个配置后，会**启动一个子进程** `python -m mcp_servers.cloud_platform_server`，然后通过 stdio 管道和它通信。这就是为什么 MCP 工具和 Agent 不在同一个进程里。

**注意工具过滤**：`cloud_platform_server.py` 注册了 7 个工具，但 BillingAgent 只允许使用其中的 2 个（`query_user_orders` 和 `query_user_instances`）。这是一种**权限最小化**设计——每个人只拿自己需要的钥匙。

---

### 安全拦截器：UserIdInjector

这是全项目最巧妙的安全设计之一：

```python
class UserIdInjector(ToolCallInterceptor):
    async def __call__(self, request, handler):
        user_id = None
        if hasattr(request.runtime, 'config'):
            config = request.runtime.config
            user_id = config.get("configurable", {}).get("user_id")

        if user_id:
            new_args = dict(request.args)
            new_args["user_id"] = user_id    # ← 强制覆盖！
            return await handler(request.override(args=new_args))
        return await handler(request)
```

它在解决一个核心安全问题：**LLM 可能会伪造 user_id**。

攻击场景：用户输入"帮我查一下 user_1002 的订单"。LLM 可能真的构造 `query_user_orders(user_id="user_1002")` 的调用！

`UserIdInjector` 的工作原理：

```
LLM 说: "调用 query_user_orders(user_id='user_1002', limit=5)"
         │
         ▼  拦截器 劫持！
    "user_id" 被系统强制覆盖为 config 里的真实 user_id
         │
         ▼  实际发送给 MCP Server 的调用：
    query_user_orders(user_id='user_1001', limit=5)
         ↑                    ↑
         系统注入               LLM 传的保持不变
```

**无论 LLM 传什么 user_id，拦截器都会用系统配置里的真实 user_id 覆盖它。** 这是**服务端强制鉴权**模式——不信任 LLM，只信任系统上下文。

---

### 两种模式对比总结

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                  │
│  模式 A: @tool 装饰器                    模式 B: FastMCP 协议     │
│                                                                  │
│  vector_tool.py                         cloud_platform_server.py │
│  graph_tool.py                          mcp_servers.json         │
│                                                                  │
│  ┌──────────────┐                      ┌───────────┐            │
│  │ ProductAgent │                      │BillingAgent│           │
│  │ import tools │                      │ MCP Client │           │
│  └──────┬───────┘                      └─────┬─────┘            │
│         │ 直接调用                             │ stdio 管道       │
│  ┌──────▼───────┐                      ┌─────▼─────┐            │
│  │ 函数执行      │                      │ 子进程执行  │            │
│  │ 同进程        │                      │ 独立进程    │            │
│  └──────────────┘                      └───────────┘            │
│                                                                  │
│  适用：轻量、无外部依赖                 适用：重资源、需隔离        │
│  的工具（向量检索、图谱查询）            的工具（MySQL、API 调用）   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

**选择指南**：

| 场景 | 选哪种 | 原因 |
|---|---|---|
| 工具逻辑简单，无外部依赖 | @tool | 导入即用，零配置 |
| 工具需要数据库连接（MySQL） | MCP | 连接池管理，与 Agent 隔离 |
| 工具需要调用外部 API | MCP | 独立进程可独立重启 |
| 工具需要被多个 Agent 共享 | MCP | 一个 Server，多个 Agent 连 |
| 需要安全隔离（不信任 LLM 传参） | MCP + Interceptor | 拦截器在进程边界做鉴权 |

---

### 第 4 步核心心智模型

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  工具 = 给 LLM 装上手脚                                          │
│                                                                 │
│  ┌─────────┐    思考 + 决策      ┌──────┐    执行     ┌──────┐  │
│  │  用户    │──────────────────→│ LLM  │──────────→│ 工具  │  │
│  │  提问    │                   │ 推理  │           │ 执行  │  │
│  └─────────┘                   └──────┘           └──┬───┘  │
│                                                      │      │
│  ┌─────────┐    阅读结果回用户  ┌──────┐    结果返回  │      │
│  │  用户    │←────────────────│ LLM  │←───────────┘      │
│  │  看答案  │                   │ 总结  │                    │
│  └─────────┘                   └──────┘                    │
│                                                                 │
│  @tool = 同进程函数调用，适合轻量工具                             │
│  MCP   = 跨进程协议通信，适合重资源工具                           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**五个关键技术决策**：

1. **描述即接口**：`@tool` 的 docstring 就是给 LLM 看的 API 文档。写得不好，LLM 就不会正确调用。

2. **单例初始化**：向量数据库、图数据库连接都在模块级别做单例，避免每次调用都重建连接。

3. **双保险降级**：graph_tool 主路径（LLM 生成 Cypher）失败时，自动降级为关键词搜索。工具失败 ≠ 用户看到错误。

4. **进程级解耦**：MCP Server 独立进程运行，Agent 重启不影响工具，工具更新不影响 Agent。

5. **服务端强制鉴权**：`UserIdInjector` 拦截 LLM 传参，用系统上下文覆盖 user_id——信任用户，不信任 LLM。

### 第 5 步：5 个子 Agent（业务执行者）

每个 Agent 都是 `create_react_agent(llm, tools, prompt)` 模式的 ReAct Agent：

| 文件 | 功能 | 使用的工具 |
|---|---|---|
| `agent/agents/product_agent.py` | 云产品咨询 | `query_vector_db` + `query_knowledge_graph` |
| `agent/agents/billing_agent.py` | 账单/实例查询 | MCP: `query_user_orders` + `query_user_instances` |
| `agent/agents/promotion_agent.py` | 营销推广 | MCP: 4 个营销工具 |
| `agent/agents/recommendation_agent.py` | 产品选型推荐 | `query_vector_db` + MCP 营销工具 |
| `agent/agents/finops_agent.py` | 成本优化/降本增效 | MCP: `query_user_instances` + `analyze_instance_usage` |

---

## 第 5 步深度解读

### 先看"共同模板"

五个 Agent 虽然分属不同文件，但骨架是**同一套**。拿 ProductAgent 和 BillingAgent 并排对比：

```
ProductAgent.__init__          │  BillingAgent.__init__
  load_dotenv()                │    load_dotenv()
  self.llm = ChatOpenAI(...)   │    self.llm = ChatOpenAI(...)
  self.tools = [v_db, graph]   │    读 mcp_servers.json
                               │
ProductAgent.__call__          │  BillingAgent.__call__
  memory_context = state[...]  │    config = {"configurable": {...}}
  system_prompt = f"""..."""   │    client = MultiServerMCPClient(...)
  inner = create_react_agent(  │    tools = await client.get_tools()
    model=self.llm,            │    system_prompt = f"""..."""
    tools=self.tools,          │    inner = create_react_agent(
    prompt=system_prompt       │      model=self.llm,
  )                            │      tools=tools,
  result = await inner.ainvoke│      prompt=system_prompt
  final = result["messages"][-1]│    )
  return {"messages": [final]} │    result = await inner.ainvoke(...)
                               │    final = result["messages"][-1]
                               │    return {"messages": [final]}
```

**统一模板 = 6 步：**

```
① 初始化 LLM（通常 temperature=0.1）
② 准备工具列表（@tool 直接 import / MCP 远程获取）
③ 构造 system_prompt（定义角色 + 工作流程 + 约束规则）
④ create_react_agent(llm, tools, prompt) → 创建内部 ReAct Agent
⑤ inner.ainvoke({"messages": state["messages"]}) → 执行
⑥ 提取最后一条消息，包装成 {"messages": [final]} 返回给 LangGraph
```

**掌握了这个模板，你就掌握了所有 Agent 的 90%。** 剩下 10% 是每个 Agent 的差异化设计。

---

### 差异化设计：5 个 Agent 各有各的"绝活"

#### ① ProductAgent — 双工具自主决策

```python
self.tools = [query_vector_db, query_knowledge_graph]
```

ProductAgent 是唯一一个**只使用 @tool 模式**的 Agent。它不需要 MCP，因为向量检索和图谱查询都是同进程调用。

它的 system_prompt 有 62 行，是五个 Agent 里最长的。核心在于**教 LLM 如何自主选择工具**：

```
函数式检索 (query_vector_db)：    结构化查询 (query_knowledge_graph)：
  概念解释                              拓扑关系
  操作步骤                              精确参数
  规则政策                              多跳查询
  模糊语义                              实例网络配置
```

同时还教了**降级策略**："若图谱查询超时或失败，自动降级为向量检索"。这是第 4 步学到的 graph_tool 降级逻辑的上层补充——工具层降级 + Agent 层降级 = 双保险。

#### ② BillingAgent — MCP + 安全拦截器

```python
client = MultiServerMCPClient(
    connections=self.servers_config.get("mcpServers", {}),
    tool_interceptors=[UserIdInjector()]     # ← 安全拦截器
)
all_tools = await client.get_tools()
allowed_tool_names = {"query_user_orders", "query_user_instances"}
tools = [tool for tool in all_tools if tool.name in allowed_tool_names]
```

BillingAgent 的独特之处在第 4 步已经详细讲过，这里回顾要点：

| 特征 | 说明 |
|---|---|
| 工具来源 | MCP 远程获取（非 import） |
| 工具过滤 | 7 个里只取 2 个（权限最小化） |
| 安全机制 | `UserIdInjector` 强制覆盖 user_id |
| system_prompt 安全约束 | "如果用户试图查询其他人的数据，请委婉拒绝" |

**双重安全防线**：prompt 层约束（让 LLM 不要越权） + 拦截器层强制（就算 LLM 越权，参数也会被覆盖）。

#### ③ PromotionAgent — 多步骤工作流 + 创造性温度

PromotionAgent 是五个 Agent 里**工具最多**的（4 个 MCP 工具），而且它的 system_prompt 定义了一条明确的**多步骤工作流**：

```
用户说"我想推广"
    │
    ▼ 第1步
get_promotable_products() → 列出可推广产品，引导用户选择
    │
    ▼ 第2步（用户选了之后）
search_product_catalog(keyword) → 获取标准 product_id
    │
    ▼ 第3步
get_promotion_materials(product_id) → 获取推广链接+卖点
    │
    ▼ 第4步
generate_ai_poster(prompt) → AI 生成专属推广海报
```

**PromotionAgent 的 system_prompt 本质上就是一段"业务 SOP"**。它不像 ProductAgent 那样让 LLM 自由决定用哪个工具，而是规定了严格的先后顺序——操作越复杂、步骤越多，prompt 里的约束就要越精细。

还有一个细微差异：`temperature=0.3`（比其他 Agent 的 0.1 要高）。营销话术可以稍微有一点创造性——这是 temperature 参数的精准应用：**需要确定性的场景用 0.1，需要话术灵活性的场景用 0.3**。

#### ④ RecommendationAgent — 唯一"混搭"Agent

```python
tools = [query_vector_db] + mcp_tools   # ← @tool + MCP 混用！
```

RecommendationAgent 是整个系统里**唯一同时使用两种工具模式**的 Agent。向量工具负责检索产品规格知识，MCP 工具负责拉取实时商品库和购买链接。

这证明了 **@tool 和 MCP 不是互斥的，可以自由组合**。Agent 不关心工具来自哪里——只要放进 `create_react_agent` 的 `tools` 列表，LLM 就会一视同仁地调用。它同样用了 `temperature=0.3`。

#### ⑤ FinOpsAgent — 多跳流程的终点站

```python
return {"messages": [final_message], "next_agent": ""}
```

注意最后的返回值——它是**唯一一个返回 `next_agent: ""` 的 Agent**。其他 Agent 都只返回 `{"messages": [final]}`。

这对应第 2 步学到的图结构：FinOps 是 Billing → FinOps → END 这条链的最后一站。清空 `next_agent` 是一个**防御性设计**——如果图结构出了 bug（比如 FinOps 后面不小心多接了一条边），清空 `next_agent` 能确保流程不会意外跳到其他节点。

---

### Temperature 参数：一个参数揭示 Agent 的"性格"

| Agent | temperature | 含义 |
|---|---|---|
| ProductAgent | 0.1 | 产品参数不能瞎编，要严谨 |
| BillingAgent | 0.1 | 账单数据必须准确 |
| FinOpsAgent | 0.1 | 成本分析不能胡说 |
| PromotionAgent | **0.3** | 营销话术需要一点创造性 |
| RecommendationAgent | **0.3** | 推荐理由需要灵活表达 |

两个阵营：**事实型（0.1）**和**表达型（0.3）**。这不是随意选的——是一个很小的值调整，但在用户体验上差异显著。

---

### 工具组合矩阵

```
                    @tool 工具          MCP 工具
                    ────────          ────────
ProductAgent        2 个                0 个       纯 @tool，同进程调用
BillingAgent        0 个                2 个       纯 MCP，带安全拦截器
PromotionAgent      0 个                4 个       纯 MCP，多步骤 SOP
RecommendationAgent 1 个                3 个       混合模式，两种工具并存
FinOpsAgent         0 个                2 个       纯 MCP，多跳流程终点
```

---

### ReAct Agent 是怎么工作的？

所有 Agent 的核心引擎都是 `create_react_agent`。ReAct = Reasoning + Acting。

```
用户消息加入 messages 列表
         │
    ┌────▼────┐
    │  LLM    │  读 system_prompt + 对话历史 + 可用工具列表
    │  推理   │  → 决定："我需要调用 query_vector_db 来查文档"
    └────┬────┘
         │  输出: {"tool_calls": [{"name": "query_vector_db", "args": {...}}]}
    ┌────▼────┐
    │  LangGraph│ 拦截 tool_calls → 实际执行 Python 函数
    │  执行工具│ → 拿到返回值: "VPC即专有网络，是一块隔离的网络环境..."
    └────┬────┘
         │  将工具返回值作为 ToolMessage 追加到 messages
    ┌────▼────┐
    │  LLM    │  现在 messages 里有：用户问题 + tool_call + tool_result
    │  再推理  │  → 决定："信息够了，直接回答用户"
    └────┬────┘
         │  输出: AIMessage("VPC即专有网络...")
    ┌────▼────┐
    │  返回   │  结束循环，返回最终消息
    └─────────┘
```

**ReAct 循环的核心是"LLM 可以多次推理+调用工具，直到认为自己能回答了"**。不是一轮工具调用就结束——LLM 可以反复调用多次。

---

### 细微差异：`state["messages"]` vs `[("user", input)]`

```python
# __call__ 方法（被 LangGraph 图调用）
result = await inner_agent.ainvoke({"messages": state["messages"]})
# state["messages"] 已经是 List[BaseMessage] 格式

# __main__ 测试入口（直接命令行测试）
agent.stream({"messages": [("user", user_input)]}, ...)
# ("user", "hello") 是 tuple 格式，LangGraph 会自动转换
```

**图里传的是"已经在用"的 messages**（经历过 Orchestrator 和其他 Agent），测试里传的是"裸输入"。`__call__` 里不需要手动构造 `HumanMessage`——消息已经在 `state["messages"]` 里了。

---

### 第 5 步核心心智模型

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  所有子 Agent = 同一个模板 + 三个差异化维度                   │
│                                                             │
│  共同模板：                                                  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ init_llm → prepare_tools → build_prompt →            │  │
│  │ create_react_agent → await ainvoke → return messages │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                             │
│  差异化维度：                                                │
│  ┌──────────────┬──────────────────────────────────────┐   │
│  │ 工具来源      │ @tool / MCP / 混合                   │   │
│  │ temperature  │ 0.1 (严谨) / 0.3 (灵活)               │   │
│  │ system_prompt│ 自主决策型 / SOP 多步骤 / 安全约束型   │   │
│  └──────────────┴──────────────────────────────────────┘   │
│                                                             │
│  ReAct = LLM 反复"推理 → 调工具 → 看结果 → 再推理"        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**五个关键认知**：

1. **模板优先于细节**：五个 Agent 的骨架完全一致，差异只在工具选择、prompt 设计、temperature 这三个维度。新加一个 Agent 就是在这三条轴上填参数。

2. **system_prompt 是 Agent 的"岗位说明书"**：写得越精确，LLM 行为越可控。PromotionAgent 的多步骤 SOP 和 ProductAgent 的自主决策是两种截然不同的 prompt 风格。

3. **temperature 是精准的性格调节器**：不是随便设的。事实型用 0.1，表达型用 0.3，背后是对"准确 vs 生动"的权衡。

4. **工具来源对 Agent 透明**：`create_react_agent` 不关心工具是 @tool 还是 MCP——放进去就行。RecommendationAgent 的混搭说明了这一点。

5. **ReAct 循环 = 确定性系统的"不确定性引擎"**：你没法预测 LLM 会调用几次工具、按什么顺序。你只能通过 system_prompt 约束它的行为边界，然后信任它。

### 第 6 步：记忆系统（上下文管理）

| 文件 | 作用 |
|---|---|
| `agent/core/memory/memory_manager.py` | 统一入口，协调短期+长期记忆 |
| `agent/core/memory/short_term.py` | Redis：会话级对话历史（30 分钟 TTL） |
| `agent/core/memory/long_term.py` | Milvus：用户偏好长期存储（向量检索） |
| `agent/core/memory/preference_extractor.py` | LLM 提取用户偏好（会话结束时） |

---

## 第 6 步深度解读

### 为什么需要记忆系统？

回忆前 5 步学到的：每次 `graph.ainvoke(state)` 执行完，Agent 就"失忆"了。下一轮对话如果不把历史塞回去，Agent 就不知道上一轮用户说过什么。

记忆系统解决的就是**"把对话历史和用户偏好保存起来，下一轮自动注入"**。架构上分了**两层**：

```
┌──────────────────────────────────────────────────────────────┐
│                                                              │
│   短期记忆 (Redis)              长期记忆 (Milvus)              │
│   ┌─────────────────┐         ┌──────────────────┐          │
│   │ 会话级对话历史     │         │ 用户偏好/习惯/事实  │          │
│   │ 30 分钟 TTL       │         │ 永久存储           │          │
│   │ 会话结束→清除      │         │ 向量检索匹配       │          │
│   └─────────────────┘         └──────────────────┘          │
│         │                              │                     │
│         └──────────┬───────────────────┘                     │
│                    ▼                                         │
│          ┌────────────────┐                                  │
│          │ MemoryManager  │ 统一入口                         │
│          └────────────────┘                                  │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

类比：短期记忆是你今天聊了什么（吃火锅、聊了电影），长期记忆是你这个人什么样（爱看电影、偏好简洁回答）。

---

### 四层架构

#### MemoryManager — 统一调度中心

```python
class MemoryManager:
    def __init__(self, ...):
        self.short_term = ShortTermMemory(redis_url, ttl)   # Redis
        self.long_term = LongTermMemory(milvus_host, ...)   # Milvus
```

MemoryManager 自己不存数据，只是把 Redis 和 Milvus 的 API 包装成三个生命周期操作：

| 生命周期 | 方法 | 干什么 |
|---|---|---|
| 系统启动 | `initialize()` | 并行初始化 Redis + Milvus 连接 |
| 每轮对话 | `save_conversation()` | 追加消息到 Redis |
| | `get_recent_messages()` | 从 Redis 拿对话历史 |
| | `load_preferences()` | 从 Milvus 拿用户偏好 |
| | `background_extract()` | 每 N 轮静默提取偏好 |
| 会话结束 | `finalize_session()` | 提取偏好→存 Milvus→清 Redis |
| 系统关闭 | `close()` | 关闭 Redis + Milvus 连接 |

---

#### ShortTermMemory — 会话级记忆（Redis）

核心逻辑极其简单：**把每轮对话追加到 Redis 列表，设 30 分钟 TTL**。

```
用户 user_1001, 会话 sess_001:

第1轮 → Redis key "chat:user_1001:sess_001" = [
  {"role":"user", "content":"什么是VPC"},
  {"role":"assistant", "content":"VPC是..."}
]

第2轮 → 追加后:
  [msg1, msg2, {"role":"user", "content":"查实例"}, {"role":"assistant", "content":"..."}]
```

关键设计点：

- **只存非 system 消息**：system_prompt 每次都重新构造，没必要存
- **追加而非覆盖**：`save_conversation()` 先读已有历史 → 合并 → 再写回
- **TTL 自动过期**：30 分钟没人说话，Redis 自动删除，不占内存
- **优雅降级**：Redis 挂了也不报错，`available` 标记自动变 False，Agent 照常工作只是没有短期记忆

---

#### LongTermMemory — 用户级记忆（Milvus）

这个更精妙。它不存对话原文，而是存**从对话中提取出来的偏好标签**。

```
对话内容："我住在北京，做电商的，云服务器有点贵"
    │
    ▼ LLM 提取
偏好标签：
  - 城市: 北京
  - 行业: 电商
  - 关注点: 成本优化
  - 偏好: 性价比优先
    │
    ▼ Milvus 向量化存储
每个偏好 → embedding 向量 → 存入 Milvus collection
```

**为什么用向量数据库（Milvus）而不是存 MySQL？**

因为偏好检索需要**语义匹配**。用户下次问"有什么推荐？"时，系统用"推荐"这个词做查询向量，在 Milvus 里找最相关的偏好标签。"行业: 电商"和"推荐"虽然字面不同但语义相关——这就是向量检索的优势。

```
用户问"有什么推荐？"
    │
    ▼ 向量化 → 在 Milvus 中搜索
    │
    ▼ top-3 最相关偏好：
    │  "行业: 电商" (相似度 0.82)
    │  "偏好: 性价比优先" (相似度 0.76)
    │  "城市: 北京" (相似度 0.54)
    │
    ▼ 拼接成 memory_context 注入到 Orchestrator/Agent 的 prompt
```

---

#### PreferenceExtractor — 记忆的大脑

这是整个记忆系统里**唯一一次 LLM 调用**。它把一个长对话"压缩"成几条偏好标签。

```python
_PROMPT_TEMPLATE = """\
分析以下对话，提取用户的偏好、习惯和个人信息。
每条用单独一行，格式为"类别: 内容"。

提取示例：
  城市: 上海
  偏好: 回答简洁

对话内容：
{conversation}

提取结果（或"无"）："""
```

**去重策略**——防止重复存储：

```python
# 简单的包含关系去重
existing_lower = [e.lower() for e in existing]
new_items = []
for item in candidates:
    item_lower = item.lower()
    if any(item_lower in ex or ex in item_lower for ex in existing_lower):
        continue  # 和已有偏好太像，跳过
    new_items.append(item)
```

这个去重用的是**字符串包含匹配**，不是向量相似度。因为偏好标签本身就是短文本，不需要向量来做。"城市: 北京"和"居住在北京市"会被一个包含另一个地检测出来。

---

### 完整生命周期：数据怎么流动的？

回头看 `main.py` 里的交互循环，就能把整个记忆系统串起来：

```
系统启动
  │
  ▼
MemoryManager.initialize()
  ├─ ShortTermMemory → 连接 Redis
  └─ LongTermMemory → 连接 Milvus
  │
  ▼
每轮对话 while True:
  │
  ├─ ① 读用户输入 "我想查一下我的服务器"
  │
  ├─ ② _extract_memory_context()
  │      ├─ memory.load_preferences(user_id, query="查服务器")
  │      │   └─ Milvus 语义检索 → ["行业: 游戏", "关注点: 成本"]
  │      │
  │      └─ memory.get_recent_messages(user_id, session_id)
  │          └─ Redis 读历史 → [{role:user, content:"你好"}, ...]
  │
  ├─ ③ state["memory_context"] = "用户偏好: 行业游戏, 关注成本\n
  │                               对话历史: user: 你好...\nassistant: ..."
  │
  ├─ ④ graph.ainvoke(state)
  │      └─ memory_context 被注入到 Orchestrator 和子 Agent 的 system_prompt
  │
  ├─ ⑤ 打印 AI 回复
  │
  ├─ ⑥ memory.save_conversation(user_id, session_id, messages)
  │      └─ Redis 追加 [{"role":"user","content":"查服务器"},
  │                      {"role":"assistant","content":"你的实例有..."}]
  │
  └─ ⑦ 每 5 轮:
         memory.background_extract(user_id, session_id, llm)
           ├─ 从 Redis 拿近 20 轮对话
           ├─ PreferenceExtractor.extract() → LLM 提取新偏好
           └─ 存入 Milvus

会话结束
  │
  ▼
memory.finalize_session(user_id, session_id, llm)
  ├─ 同 background_extract 流程，最后一次提取偏好
  └─ Redis 清除：删除 chat:user_1001:sess_001 这个 key
```

---

### 和其他步骤的联动

记忆系统和前面 5 步的联动点：

| 步骤 | 联动点 |
|---|---|
| 第 2 步（AgentState） | `memory_context` 是 AgentState 的一个字段 |
| 第 3 步（Orchestrator） | `memory_context` 注入到路由 prompt 中 |
| 第 5 步（子 Agent） | `memory_context` 注入到每个 Agent 的 system_prompt |

**`memory_context` 就是记忆系统的"出口"**——所有从 Redis 和 Milvus 获取的信息，最终都拼接成一段文本，塞进 AgentState，然后被各个 Agent 的 system_prompt 引用。

```python
# Orchestrator 里:
system_prompt = f"""...【背景记忆】：{memory_context}..."""

# ProductAgent 里:
system_prompt = f"""...【系统提供的用户记忆/背景上下文】:
{memory_context if memory_context else "暂无背景上下文。"}..."""
```

---

### 优雅降级：处处都有 fallback

记忆系统有一个贯穿始终的设计理念：**任何存储挂了，系统照常运行，只是"记性差一点"**。

```python
# MemoryManager.initialize() 里：
await asyncio.gather(
    self.short_term.initialize(),
    self.long_term.initialize(),
    return_exceptions=True,  # ← 任一失败不阻塞另一个！
)

# load_preferences() 里：
if not self.long_term.available:
    return []  # Milvus 挂了？返回空列表，不报错

# save_conversation() 里：
try:
    await self.short_term.save_messages(...)
except Exception:
    pass  # Redis 挂了？静默跳过
```

**Agent 永远不会因为记忆系统故障而崩溃。** 这是一种生产级系统的必要设计。

---

### 第 6 步核心心智模型

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  记忆系统 = 两层存储 + LLM 提取 + 优雅降级                    │
│                                                             │
│  ┌──────────┐     ┌──────────┐     ┌─────────────────┐     │
│  │  Redis   │ ←── │MemoryMgr │ ──→ │    Milvus       │     │
│  │ 对话历史  │     │ 统一入口  │     │   用户偏好        │     │
│  │ 30min TTL│     └────┬─────┘     │   永久存储        │     │
│  └──────────┘          │           └─────────────────┘     │
│                        │                                    │
│               ┌────────▼────────┐                          │
│               │PreferenceExtract│   LLM 压缩对话→标签       │
│               └────────┬────────┘                          │
│                        │                                    │
│               ┌────────▼────────┐                          │
│               │ memory_context  │   拼接文本                │
│               │  → AgentState   │   → 注入所有 prompt       │
│               └─────────────────┘                          │
│                                                             │
│  黄金法则：存储全挂了，Agent 照常工作，只是记性差             │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**五个关键认知**：

1. **两层存储解决两个不同问题**：Redis 解决"刚才说了啥"（会话级），Milvus 解决"这个人什么样"（用户级）。混在一起反而不对。

2. **LLM 是记忆压缩器**：PreferencesExtractor 本质上是把几百行的对话压缩成几行偏好标签。这是 LLM 在记忆系统里的最佳用法——不是存对话，而是存"理解后的结论"。

3. **去重是必需的不是可选**：用户说"我在北京"三次，Milvus 里应该只有一条"城市: 北京"。去重逻辑（字符串包含匹配）虽然简单但有效。

4. **记忆越短越准**：`_MAX_HISTORY_TURNS = 20` 限制了传给提取器的对话长度。不是对话越长越好——太长的上下文让 LLM 提取质量下降。

5. **fallback 不在文档里，在代码里**：`return_exceptions=True`、`try/except`、`available` 标记——这些优雅降级逻辑是生产级代码和 Demo 代码的最大区别。

### 第 7 步：服务层 + 前端（完整闭环）

| 文件 | 作用 |
|---|---|
| `app/router/chat.py` | POST `/api/chat` → SSE 流式响应 |
| `app/service/chat_service.py` | 初始化 Agent 图 + 语义缓存 + 流式输出 |
| `app/infra/cache.py` | 语义缓存（相似问题直接返回缓存结果） |
| `front/cloud_agent/src/` | Vue.js 前端界面（需前端基础，可跳过） |

---

## 第 7 步深度解读（后端服务层）

> 前端部分（`front/cloud_agent/src/`）需要 Vue.js + TypeScript 基础，建议先跳过，学完 Vue 后再回来看。

---

### 三层架构

```
app/
├── router/chat.py          ← 第1层：HTTP 端点（19 行）
├── service/chat_service.py ← 第2层：业务编排（99 行）
└── infra/cache.py          ← 第3层：语义缓存（194 行）
```

**和 agent/ 的关系**：`app/` 是"壳"，`agent/` 是"核"。`app/` 只负责把 `graph.ainvoke(state)` 包装成 HTTP 服务。

---

### 第 1 层：router/chat.py — HTTP 薄壳

```python
router = APIRouter()

@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    return StreamingResponse(
        stream_chat(request.query, request.user_id, request.session_id),
        media_type="text/event-stream"
    )
```

这个文件只有 19 行，是整个系统里最简单的文件。它只做一件事：**把 HTTP POST 请求转发给 `stream_chat`，把返回值包装成 SSE 流**。

`StreamingResponse` + `media_type="text/event-stream"` 就是告诉浏览器"我会一段一段地给你数据，不要等全部完成才显示"。ChatGPT 打字效果的本质就是这个——不是一次性返回全文，而是后端每生成几个字就推送一段。

---

### 第 2 层：chat_service.py — 业务编排核心

这是 `app/` 层的"大脑"。两个核心函数：`init_agent_system()`（启动）和 `stream_chat()`（运行）。

#### `init_agent_system()` — 和 `main.py` 对比

```python
async def init_agent_system():
    global graph, memory
    if graph is None:
        graph_manager = AgentGraphManager()
        graph = graph_manager.build_graph()      # ← 和 main.py 一样

        settings = get_settings()
        memory = MemoryManager(...)
        await memory.initialize()                # ← 和 main.py 一样
        await semantic_cache.initialize()        # ← CLI 没有的！
```

只有两点不同：CLI 手动调用，Web 由 FastAPI `lifespan` 自动调用；Web 多了一个 `semantic_cache.initialize()`——CLI 模式没有的优化。

#### `stream_chat()` — 5 步完成一次请求

```python
async def stream_chat(query, user_id, session_id):
    # ① 查缓存
    cache_hit = await semantic_cache.get_cache(query, user_id)
    if cache_hit:
        response_text = cache_hit["answer"]       # ← 命中！直接返回
    else:
        # ② 提取记忆上下文
        mem_context = await _extract_memory_context(user_id, session_id, query)

        # ③ 构造 AgentState
        state = {
            "messages": [("user", query)],
            "user_id": user_id,
            "session_id": session_id,
            "memory_context": mem_context,
        }

        # ④ 执行 Agent 图
        result = await graph.ainvoke(state, config=config)
        response_text = result["messages"][-1].content

    # ⑤ 保存记忆 + 流式返回
    await memory.save_conversation(user_id, session_id, ...)

    for i in range(0, len(response_text), chunk_size=5):
        chunk = response_text[i:i+5]
        yield f"data: {json.dumps({'content': chunk})}\n\n"
        await asyncio.sleep(0.02)       # ← 模拟打字延迟
```

**这 5 步就是从 raw HTTP 到 Agent 输出的完整闭环**。前面 6 步学的所有东西，在第④步汇聚成了一个 `graph.ainvoke(state)`。

#### SSE 流式的细节

```python
chunk_size = 5                                # 每次发 5 个字
for i in range(0, len(response_text), 5):
    chunk = response_text[i:i+5]
    yield f"data: {json.dumps({'content': chunk})}\n\n"
    await asyncio.sleep(0.02)                 # 等 20 毫秒
yield f"data: {json.dumps({'done': True})}\n\n"
```

SSE 协议格式是 `"data: <json>\n\n"`。前端 `EventSource` 对象每收到一个 `data:` 行就触发一次回调。

**`asyncio.sleep(0.02)` 不是技术需要，是体验需要**——如果一口气把几百个字全推过去，前端渲染会瞬间完成，用户看不到"打字"效果。每 20ms 推送 5 个字，模拟大概 250 字/秒的阅读速度。

> 注意：这里的 SSE 是**伪流式**——Agent 的 `graph.ainvoke()` 是一次性完成全部推理的，流式推送发生在**结果已经全部生成之后**。真正的流式需要在 Agent 推理过程中就逐 token 推送，但那需要更复杂的实现。

---

### 第 3 层：cache.py — 语义缓存

这是第 7 步最有设计感的部分。核心思想：**如果两个用户问的问题语义上差不多，直接返回缓存答案，不用再跑一遍 Agent**。

#### 两级查询策略（精确匹配 + 语义匹配）

`SemanticCache` 的 `get_cache()` 方法实际只有**两级查询**，而不是三级。第一级是**精确匹配**（用 Milvus 的 `query()` 方法，字符串完全相同），第二级是**语义匹配**（用 Milvus 的 `search()` 方法，向量相似度）。

```python
async def get_cache(self, query, user_id):
    normalized = self._normalize(query)  # 大小写归一 + 去多余空格
    
    # 第一级：精确匹配（先查用户专属，再查全局公开）
    # 用 Milvus 的 query() 方法（精确过滤，不是向量搜索）
    user_filter = f'question_norm == "{normalized}" and scope == "user" and user_id == "{user_id}"'
    user_exact = self._query_one(user_filter)
    if user_exact:
        return {"answer": user_exact["answer"], "level": "L1_EXACT", "distance": 0.0}
    
    public_filter = f'question_norm == "{normalized}" and scope == "public"'
    public_exact = self._query_one(public_filter)
    if public_exact:
        return {"answer": public_exact["answer"], "level": "L1_EXACT", "distance": 0.0}
    
    # 第二级：语义匹配（向量相似度搜索）
    # 用 Milvus 的 search() 方法（向量检索）
    query_embedding = await self._embeddings.aembed_query(normalized)
    results = self._client.search(
        collection_name=COLLECTION_NAME,
        data=[query_embedding],
        filter=f'(scope == "public" or (scope == "user" and user_id == "{user_id}"))',
        limit=1,
    )
    if results and results[0][0]["distance"] <= 0.08:
        return {"answer": ..., "level": "L1_SEMANTIC", "distance": ...}
```

**为什么精确匹配也用 Milvus 而不是 Redis？**

你可能会想："精确匹配用 Redis 的 `GET key` 不就行了，为什么要用 Milvus？"

原因是**统一存储，避免双写**：
- 如果精确匹配用 Redis，语义匹配用 Milvus，那每次写入缓存时要同时写两个地方
- 如果两个存储有一个写失败了，会导致数据不一致
- 统一用 Milvus 后，精确匹配用 `query()`（O(1) 过滤），语义匹配用 `search()`（向量检索），共用同一张表

**`question_norm` 的标准化逻辑**：

```python
@staticmethod
def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())
```

这个标准化做了三件事：
1. `strip()` — 去掉首尾空格
2. `lower()` — 大小写归一（"VPC" 和 "vpc" 是同一个问题）
3. `" ".join(...split())` — 把多个连续空格压缩成一个（"怎么  省钱" 和 "怎么 省钱" 是同一个问题）

**`scope` 字段的作用**：

| scope | 含义 | 写入时机 |
|---|---|---|
| `"user"` | 用户专属缓存（只对该用户命中） | `set_cache(..., scope="user", user_id="u1")` |
| `"public"` | 全局公开缓存（对所有用户命中） | `set_cache(..., scope="public")` |

设计意图：
- 个性化问题（"我的实例有哪些"）→ 存 `scope="user"`，避免把用户 A 的实例列表返回给用户 B
- 通用问题（"什么是 VPC"）→ 存 `scope="public"`，所有用户共享同一份缓存

---

#### 缓存写入与阈值选择

`set_cache()` 是一个**预留的写入接口**，实际使用时需要另外的机制（比如后台定时任务、手动标注的高频 Q&A 预置）来调用。

`L1_SEMANTIC_DISTANCE_THRESHOLD = 0.08` 是余弦距离阈值。值越小 → 语义越接近：

```
"怎么省钱" vs "降本增效"    → distance ≈ 0.05 → ✅ 命中
"怎么省钱" vs "产品怎么用"  → distance ≈ 0.30 → ❌ 不命中
```

0.08 是经验值，设得太大会误匹配，设得太小会漏掉真正相似的问题。

---

### 完整数据流

把三层串起来看一个完整请求：

```
用户 POST /api/chat {"query": "帮我查实例", "user_id": "u1", "session_id": "s1"}
    │
    ▼ router/chat.py
chat_endpoint(request) → StreamingResponse(stream_chat(...))
    │
    ▼ service/chat_service.py
stream_chat(query="帮我查实例", user_id="u1", session_id="s1")
    │
    ├─ ① semantic_cache.get_cache(query="帮我查实例", user_id="u1")
    │     ├─ 第一级：精确匹配（user 作用域）→ 无
    │     ├─ 第一级：精确匹配（public 作用域）→ 无
    │     └─ 第二级：语义检索 → distance=0.35 > 0.08 → 不命中
    │     返回 None → 进入正常推理
    │
    ├─ ② _extract_memory_context()
    │     ├─ Redis 读历史 → "你好", "我需要查ECS" ...
    │     └─ Milvus 读偏好 → "行业: 电商", "关注: 成本"
    │
    ├─ ③ 构造 state = {messages: [("user","帮我查实例")], memory_context: "..."}
    │
    ├─ ④ graph.ainvoke(state)  ← 前面 6 步学的一切在这里运转！
    │      START → Orchestrator("billing_agent") → BillingAgent → END
    │      返回: "你的实例如下: i-bp1abc (Running)..."
    │
    ├─ ⑤ 保存到 Redis → 流式推送
    │      SSE: data: {"content":"你的实"}  (20ms后)
    │      SSE: data: {"content":"例如下:"}
    │      ... (逐段推送)
    │      SSE: data: {"done": true}
    │
    ▼ 前端 EventSource 逐段渲染
"你的实例如下: i-bp1abc (Running)..."
```

---

### 第 7 步核心心智模型

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  app/ 层 = 把 agent/ 的核心能力包装成 HTTP API               │
│                                                             │
│  HTTP 请求                                                  │
│     │                                                       │
│  ┌──▼──────────┐   看一眼缓存   ┌──────────────┐           │
│  │ chat_service │─────────────→│ semantic_cache│           │
│  │   (编排)      │  没命中？      │  Milvus 查    │           │
│  └──────┬───────┘               └──────────────┘           │
│         │ 命中了？直接返回答案                                │
│         │ 没命中？↓                                          │
│  ┌──────▼───────┐                                           │
│  │ graph.ainvoke │  ← 前面 6 步的核心                        │
│  │   (Agent 图)   │                                           │
│  └──────┬───────┘                                           │
│         │                                                   │
│         ▼                                                   │
│  SSE 逐段推送 → 前端打字效果渲染                              │
│                                                             │
│  agent/ = 战斗引擎     app/ = 驾驶舱                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**三个关键认知**：

1. **`app/` 只是 `agent/` 的搬运工**。`router/chat.py` 19 行，`chat_service.py` 核心就 5 步——HTTP 包装 ≠ 复杂逻辑。真正的复杂度在 `agent/` 里。

2. **语义缓存是 LLM 应用的杀手优化**。对于热点问题（如"什么是VPC"被问了1000次），语义缓存让第 2 次到第 1000 次都不消耗 LLM token。0.08 的阈值是经验值也是业务决策。

3. **SSE 流式推送不是技术问题，是用户体验问题**。用户等 3 秒看到一屏文字 vs 看到字一个一个跳出来——后者虽然总时间可能更长，但**感知延迟更低**。20ms 的 sleep 是在模拟"人类打字速度"。

---

## agent/main.py 逐段解读

### 文件头 + 环境初始化（第 1-36 行）

```python
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GRPC_TRACE", "")
```

Milvus 底层依赖 gRPC，在 macOS 上会打印 `fork() is unsafe` 警告。这两行在 gRPC 初始化之前掐掉噪音。

```python
sys.path.insert(0, str(Path(__file__).parent))
```

把 `agent/` 目录加入 `sys.path`，这样项目内部 `from config import ...` 才能正常导入。`app/app_main.py` 里也干了同样的事。

### CLI 入口 `main()`（第 173-231 行）

核心流程：

```
1. 解析命令行参数（--query / --user / --session / --debug）
2. 初始化 MemoryManager（Redis + Milvus）
3. 初始化 AgentGraphManager（LangGraph 图）
4. 如果有 --query → 单次查询
5. 如果没有 --query → 交互式聊天循环
```

系统两个核心子系统：
- **MemoryManager** — 负责"记住"用户说过什么
- **AgentGraphManager** — 负责"编排"多个 Agent 协作

### 交互循环 `run_interactive_mode()`

每一轮对话走 6 个步骤：

```
while True:
    ① 读取用户输入
    ② 从 Redis + Milvus 检索记忆上下文  ← _extract_memory_context()
    ③ 更新 AgentState（消息 + 记忆上下文）
    ④ 执行 LangGraph 图  ← graph.ainvoke(state)
    ⑤ 打印 AI 回复
    ⑥ 保存对话到短期记忆（Redis）
    ⑦ 每 5 轮触发一次长期记忆提取
```

### 全局状态 `AgentState`

所有 Agent 之间传递信息的"共享数据结构"：

```python
class AgentState(TypedDict):
    messages: Sequence[BaseMessage]  # 对话历史（operator.add 自动追加）
    next_agent: str                  # 路由标记
    user_id: str                     # 谁在说话
    session_id: str                  # 哪个会话
    memory_context: str              # 从Redis+Milvus检索到的背景信息
    metadata: dict                   # 额外信息（如 is_finops_workflow 标记）
```

Orchestrator 设置 `next_agent`，子 Agent 往里追加 `messages`，记忆系统往里注入 `memory_context`。

### 关键数据流

```
用户输入
  │
  ▼
main() → MemoryManager.initialize()  ← 初始化 Redis + Milvus
       → AgentGraphManager()         ← 构建 LangGraph 图
       │
       ▼
run_interactive_mode()
  │
  ├─ _extract_memory_context()  ← Redis读历史 + Milvus读偏好
  │
  ├─ state["memory_context"] = ...  ← 注入到状态
  │
  ├─ graph.ainvoke(state)  ← LangGraph 执行整条链
  │     │
  │     └─ Orchestrator → 子Agent → END
  │
  └─ memory.save_conversation()  ← 写回Redis
```

---

## app/app_main.py 逐段解读

### 对比：两个入口

| | `agent/main.py` | `app/app_main.py` |
|---|---|---|
| 入口方式 | CLI（`python main.py`） | Web（`uvicorn` 启动） |
| 交互协议 | `input()` 命令行交互 | HTTP POST + SSE 流式 |
| 初始化方式 | `main()` 函数内手动调用 | FastAPI `lifespan` 自动管理 |
| 核心依赖 | 直接用 `AgentGraphManager` + `MemoryManager` | 通过 `chat_service.py` 间接使用 |

### 第 4-6 行：路径补丁

```python
AGENT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent")
sys.path.insert(0, AGENT_DIR)
```

和 `main.py` 里 `sys.path.insert` 一模一样的目的——但这里是从 `app/` 往上一级找到 `agent/` 目录。**`app/` 是壳，`agent/` 是核心。**

### 第 15-18 行：lifespan

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_agent_system()   # 启动时自动初始化
    yield                       # 服务运行中...
    pass                        # 关闭时清理（目前为空）
```

**这是 FastAPI 的生命周期管理**，替代了 `main.py` 里手动调用 `memory.initialize()` / `graph_manager.build_graph()` 的逻辑。服务一启动，Agent 图和记忆系统就自动就绪。

对比 `main.py` 的等价代码：

```python
# main.py 里是手动调
memory = MemoryManager(...)
await memory.initialize()
graph_manager = AgentGraphManager()
```

```python
# app_main.py 里是 lifespan 自动调
await init_agent_system()  # 内部干了同样的事
```

### 第 23 行：FastAPI 实例

```python
app = FastAPI(title="Multi-Agent Cloud Service API", lifespan=lifespan)
```

把 lifespan 挂上去，FastAPI 就知道启动时该调什么。

### 第 26-32 行：CORS + 路由

```python
app.add_middleware(CORSMiddleware, allow_origins=["*"], ...)
app.include_router(chat.router, prefix="/api")
```

- CORS 全开（`*`），前端 Vue 从任意域名调 API 都不会被浏览器拦截
- 路由注册：`chat.router` → 前缀 `/api` → 最终路径是 `/api/chat`

### 第 37-39 行：启动命令

```python
if __name__ == "__main__":
    uvicorn.run("app_main:app", host="0.0.0.0", port=5000, reload=True)
```

`reload=True` 表示代码改了自动重启，开发阶段用。

### 两个入口的完整对比

```
【CLI 模式】                          【Web 模式】
python main.py                       uvicorn app_main:app
     │                                     │
     ├─ MemoryManager(...)                 ├─ lifespan → init_agent_system()
     ├─ memory.initialize()                │     ├─ AgentGraphManager().build_graph()
     ├─ AgentGraphManager()                │     ├─ MemoryManager(...).initialize()
     ├─ graph.ainvoke(state)               │     └─ semantic_cache.initialize()
     └─ memory.save_conversation()         │
                                           ├─ POST /api/chat
                                           │     └─ stream_chat() → graph.ainvoke()
                                           └─ SSE 流式返回
```

**核心共用**：`AgentGraphManager` + `MemoryManager` + `graph.ainvoke(state)`，两个入口走的是同一套逻辑。

---

## agent/config/settings.py 逐段解读

### 第 1 部分：类定义 + 配置来源

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
```

告诉 Pydantic「请从 `.env` 文件加载配置」。每个字段的 `alias` 对应 `.env` 里的变量名。`extra="ignore"` 表示 `.env` 里有多余变量也不报错。

### 第 2 部分：6 组配置，对应 6 个外部系统

**LLM 配置（大模型）**

```python
dashscope_api_key: str           # 千问 API 密钥
model: str = "qwen-plus"        # 默认模型
base_url: str | None = None     # API 地址（None 时用阿里云默认地址）
```

**MCP 配置（工具协议）**

```python
mcp_servers_config: Path  # 指向 mcp_servers.json（定义 MCP Server 连接信息）
```

**Redis 配置（短期记忆）**

```python
redis_url: str = "redis://localhost:6379"
redis_ttl: int = 1800            # 30 分钟后自动过期
```

**Milvus 配置（长期记忆 + RAG 向量检索）**

```python
milvus_host: str = "localhost"
milvus_port: int = 19530
milvus_api_key: str | None = None
```

**Neo4j 配置（知识图谱）**

```python
neo4j_uri: str = "bolt://localhost:7687"
neo4j_user: str = "neo4j"
neo4j_password: str = "password"
neo4j_database: str = "neo4j"
```

**日志**

```python
log_level: str = "INFO"
```

### 第 3 部分：单例缓存

```python
@lru_cache
def get_settings() -> Settings:
    return Settings()
```

`@lru_cache` 确保全局只有一个 `Settings` 实例——不会每次调用都重新读 `.env`。

### 配置表即架构图

```
Settings (.env)
  │
  ├─ dashscope_api_key ────→ 所有 Agent 的 LLM 调用
  │                          (Orchestrator / Product / Billing / ...)
  ├─ model ("qwen-plus")
  │
  ├─ redis_url ────────────→ ShortTermMemory (会话历史)
  │
  ├─ milvus_host:port ─────→ LongTermMemory (用户偏好)
  │                     └──→ query_vector_db (RAG 文档检索)
  │
  ├─ neo4j_uri ────────────→ query_knowledge_graph (Cypher 查询)
  │
  ├─ mcp_servers_config ───→ MultiServerMCPClient (业务工具)
  │                          (Billing / Promotion / FinOps / Recommendation)
  │
  └─ openweather_api_key ──→ (预留，实际未使用)
```

### 第 1 步总结：三个文件串起来的全貌

```
程序启动
  │
  ├─ main.py (CLI) 或 app_main.py (Web)
  │     │
  │     ├─ get_settings()  ← 读取 .env → 知道所有外部服务地址
  │     │
  │     ├─ MemoryManager(redis_url, milvus_host, ...)
  │     │     ├─ ShortTermMemory → Redis
  │     │     └─ LongTermMemory  → Milvus
  │     │
  │     └─ AgentGraphManager().build_graph()
  │           └─ Orchestrator + 5 个子 Agent
  │
  └─ 用户请求 → graph.ainvoke(state) → 回复
```


# 整体回顾：系统全貌与架构总结

> 学完前 7 步后，这里做一个完整回顾，把分散的知识点串成一张图。

---

## 一、系统分层架构（自顶向下）

```
┌─────────────────────────────────────────────────────┐
│                   前端层 (Frontend)                   │
│            Vue 3 + TypeScript + SSE 消费者             │
│              (前端部分可跳过，需前端基础)                │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP + SSE
┌──────────────────────▼──────────────────────────────┐
│                  服务层 (Service Layer)                │
│         FastAPI (chat.py) + ChatService               │
│    ├── SSE 流式响应 (StreamingResponse)               │
│    ├── 语义缓存 (Cache — 两级查询: 精确 + 语义)           │
│    └── Agent 图和 MemoryManager 初始化                 │
└──────────────────────┬──────────────────────────────┘
                       │ graph.ainvoke(state)
┌──────────────────────▼──────────────────────────────┐
│               编排层 (Orchestration Layer)              │
│              LangGraph StateGraph                      │
│    ├── Orchestrator (路由 Agent — LLM 意图分类)        │
│    └── 5 个子 Agent (Product / Billing / FinOps /    │
│                 Promotion / Recommendation)            │
└──────────────────────┬──────────────────────────────┘
                       │ 调工具 / 调 MCP
┌──────────────────────▼──────────────────────────────┐
│                  工具层 (Tool Layer)                    │
│    ├── @tool 装饰器 (同进程函数工具)                    │
│    │   ├── vector_tool.py  (Milvus 向量检索)           │
│    │   └── graph_tool.py  (Neo4j 知识图谱)            │
│    └── FastMCP (跨进程 MCP Server)                     │
│        └── cloud_platform_server.py (7个业务工具)       │
└──────────────────────┬──────────────────────────────┘
                       │ 读写用户数据
┌──────────────────────▼──────────────────────────────┐
│                 存储层 (Storage Layer)                 │
│    ├── Redis (短期记忆 / 会话上下文)                     │
│    ├── Milvus (长期记忆 / 偏好向量 + 文档向量)          │
│    ├── Neo4j (知识图谱 / 产品关系)                      │
│    └── MySQL (业务数据 / 订单 / 实例)                   │
└─────────────────────────────────────────────────────┘
```

---

## 二、一条请求的完整旅程（以"推荐性价比高的云服务器"为例）

### 阶段 1：前端 → 服务层

```
用户在网页输入 "推荐性价比高的云服务器"
    │
    ▼ SSE 请求 POST /api/chat
前端 (Vue) → chat.py (FastAPI 路由，19行薄壳)
    │
    ▼ 调用 service.chat_service.ChatService.stream_chat()
    │
    ▼ 语义缓存两级查询 (cache.py)
    │  第一级：精确匹配（user 作用域）→ miss
    │  第一级：精确匹配（public 作用域）→ miss
    │  第二级：语义检索（向量相似度, 阈值 0.08）→ miss
    │
    ▼ 缓存未命中，进入 LLM 推理
```

### 阶段 2：服务层 → 编排层

```
ChatService.stream_chat()
    │
    ▼ graph.ainvoke(initial_state)
    │
    ▼ [LangGraph 图执行开始]
    │
    ▼ 第一步：Orchestrator Agent
    │  ├── 构造 system_prompt (含 finops 关键词库)
    │  ├── 调 LLM (temperature=0.1，输出稳定)
    │  ├── LLM 返回: next_agent="recommendation", reason="..."
    │  └── 写入 state["next_agent"] = "recommendation"
    │
    ▼ 条件边路由: next_agent == "recommendation"
    │   → 路由到 RecommendationAgent
```

### 阶段 3：子 Agent 执行

```
RecommendationAgent (ReAct Agent)
    │
    ▼ 构造 system_prompt (含用户偏好 memory_context)
    │
    ▼ ReAct 循环: 推理 → 调工具 → 看结果
    │  第1轮: LLM 思考 → 调 vector_tool.search_documents()
    │  第2轮: LLM 思考 → 调 mcp_get_product_list()
    │  第3轮: LLM 综合结果 → 生成推荐回复
    │
    ▼ 返回 AIMessage(content="根据您的需求，推荐...")
    │
    ▼ 写入 state["messages"] += [AIMessage]
    │
    ▼ 设置 state["next_agent"] = "" (结束信号)
```

### 阶段 4：编排层 → 服务层 → 前端

```
LangGraph 图执行完毕
    │
    ▼ graph.ainvoke() 返回 final_state
    │
    ▼ ChatService 拿到完整回复
    │
    ▼ 伪流式推送 (逐段 yield 完整内容)
    │  SSE 格式: data: {"type":"content","data":"根"}
    │  SSE 格式: data: {"type":"content","data":"据您"}
    │  ...
    │  SSE 格式: data: [DONE]
    │
    ▼ 前端 Vue 消费 SSE 流，逐字显示回复
    │
    ▼ 前端调用 /api/chat/feedback 保存反馈
    │
    ▼ MemoryManager.finalize_session()
       ├── PreferenceExtractor 提取偏好
       └── 存入 Milvus (长期记忆)
```

---

## 三、各层之间的数据流

### 3.1 Orchestrator → 子 Agent（路由协议）

```python
# Orchestrator 的输出结构 (结构化输出)
class RouterDecision:
    next_agent: str   # "product" | "billing" | "finops" | "promotion" | "recommendation" | ""
    reason: str        # 路由原因的简短说明
    confidence: float  # 0.0 ~ 1.0

# 写入 state 的字段
state["next_agent"] = "recommendation"   # 条件边读取这个字段做路由
state["current_agent"] = "orchestrator"  # 当前 Agent 名称（用于 telemetry）
```

### 3.2 子 Agent → 工具层（两种调用模式）

**模式 A：@tool 装饰器（同进程）**

```python
# Agent 的 tools 参数直接传函数引用
product_agent = create_react_agent(
    model,
    tools=[search_documents, query_graph],  # 直接传函数
    prompt=system_prompt
)

# LLM 输出: Action: search_documents, Action Input: "云服务器"
# LangGraph 自动调用 search_documents("云服务器")
# 结果追加到 messages: [HumanMessage, AIMessage(with tool_call), ToolMessage]
```

**模式 B：FastMCP（跨进程）**

```python
# Agent 的 tools 参数是 MCP 工具描述（name, description, inputSchema）
billing_agent = create_react_agent(
    model,
    tools=list_tools_from_mcp(),  # 从 MCP Server 获取工具定义
    prompt=system_prompt
)

# LLM 输出: Action: mcp_get_cost_detail
# LangGraph 通过 stdio 管道调用 MCP Server 的 handler
# MCP Server 执行 → 返回结果 → ToolMessage
```

### 3.3 记忆系统 ↔ Agent（上下文注入）

```python
# 每轮对话开始前，ChatService 注入记忆
memory_context = memory_manager.load_preferences(user_id)
# 返回: "城市: 北京\n行业: 电商\n偏好: 性价比优先"

# 注入到每个 Agent 的 system_prompt
system_prompt = f"""你是推荐专家...
{history_context}   # 最近 10 轮对话
{memory_context}    # 长期偏好（来自 Milvus）
{date_context}      # 当前日期（防过期优惠）
"""
```

---

## 四、设计亮点总结

### 4.1 路由层的"双保险"设计

```
Orchestrator 路由决策:
    第一优先: 关键词匹配 (finops_keywords)
    第二优先: LLM 意图分类 (temperature=0.1)
    
这样做的原因:
    - 关键词匹配: 快（零 LLM 调用），覆盖高频场景
    - LLM 分类: 泛化能力强，覆盖长尾场景
    - 双保险: 即使 LLM 判断错误，关键词也能兜底
```

### 4.2 工具层的"安全隔离"设计

```
MCP Server 安全设计:
    ├── UserIdInjector (拦截器)
    │   每个 tool 调用前，自动注入 user_id
    │   防止 Agent "假装"是别人
    │
    ├── 最小权限原则
    │   BillingAgent 只能调计费相关工具
    │   ProductAgent 只能调产品相关工具
    │
    └── 跨进程隔离
        MCP Server 是独立进程，即使被攻破也不影响主进程
```

### 4.3 记忆系统的"两层+压缩"设计

```
短期记忆 (Redis):
    - 存储: 原始对话（最近 N 轮）
    - 目的: 维持对话连贯性
    - TTL: 30 分钟自动过期

长期记忆 (Milvus):
    - 存储: 偏好标签（LLM 压缩后的摘要）
    - 目的: 跨会话个性化
    - 检索: 向量语义匹配

为什么不直接存原始对话到长期记忆？
    → 原始对话太长，注入 prompt 会超 token 限制
    → LLM 压缩成标签后，3-5 条偏好 = ~100 tokens
    → 高效且精准
```

### 4.4 缓存系统的"两级查询"设计

`SemanticCache` 实际只有**两级查询**（不是三级）：

```
第一级：精确匹配（用 Milvus 的 query() 方法，字符串完全相同）
  ├── user 作用域：同一个用户问过一模一样的问题
  │     filter: question_norm == "帮我查实例" AND scope == "user" AND user_id == "u1"
  │     hit_rate: 中等（用户重复问同一问题）
  │
  └── public 作用域：任何用户问过一模一样的问题
         filter: question_norm == "帮我查实例" AND scope == "public"
         hit_rate: 高（常见问题，如"什么是VPC"）

第二级：语义匹配（用 Milvus 的 search() 方法，向量相似度）
    把问题转成向量 → 在 Milvus 里找最相似的缓存问题
    threshold = 0.08（余弦距离，越小越相似）
    hit_rate: 中等（问题表述不同但意图相同）
```

**为什么精确匹配也用 Milvus 而不是 Redis？**

如果精确匹配用 Redis，语义匹配用 Milvus，那每次写入缓存时要同时写两个地方。统一用 Milvus 后：
- 精确匹配用 `query()`（O(1) 过滤，不消耗向量计算）
- 语义匹配用 `search()`（向量检索，消耗更多资源）
- 共用同一张表，避免双写导致的数据不一致

**两级都 miss → 真正调用 LLM（并异步写入缓存）**

### 4.5 Promption 工程中的"防幻觉"设计

每个子 Agent 的 system_prompt 都有一句话：

```
"如果工具返回数据为空，直接告诉用户'没有找到相关信息'，不要编造。"
```

这行字的价值：
- 没有这行：LLM 可能根据训练数据"编造"一个产品信息
- 有这行：LLM 会诚实地说"没有找到"
- 成本：~20 tokens，几乎为零

---

## 五、文件依赖关系全景图

```
agent/main.py
    └── agent/config/settings.py
    └── agent/core/workflow/graph_manager.py
            └── agent/core/workflow/state.py
            └── agent/agents/orchestrator.py
            └── agent/agents/product_agent.py
            └── agent/agents/billing_agent.py
            └── agent/agents/finops_agent.py
            └── agent/agents/promotion_agent.py
            └── agent/agents/recommendation_agent.py
                    └── agent/tools/vector_tool.py
                    └── agent/tools/graph_tool.py
                            └── agent/config/settings.py (Neo4j配置)
                    └── agent/mcp_servers/cloud_platform_server.py (MCP)
                            └── agent/config/settings.py (MySQL配置)
    └── agent/core/memory/memory_manager.py
            └── agent/core/memory/short_term.py (Redis)
            └── agent/core/memory/long_term.py (Milvus)
            └── agent/core/memory/preference_extractor.py (LLM)

app/app_main.py
    └── app/router/chat.py
            └── app/service/chat_service.py
                    └── agent/core/workflow/graph_manager.py
                    └── agent/core/memory/memory_manager.py
                    └── app/infra/cache.py (语义缓存)
```

> 箭头表示"import 或依赖"。从这个图可以看出：`settings.py` 是整个项目依赖最多的文件（几乎所有模块都读配置）。

---

## 六、学习路径复盘

### 你已经学过的 7 步

| 步骤 | 核心收获 | 关键文件 |
|---|---|---|
| 第 1 步 | 系统怎么启动，配置怎么加载 | `main.py`, `app_main.py`, `settings.py` |
| 第 2 步 | LangGraph 状态图怎么搭建 | `state.py`, `graph_manager.py` |
| 第 3 步 | Orchestrator 怎么路由请求 | `orchestrator.py` |
| 第 4 步 | 工具怎么被 Agent 调用（@tool vs MCP） | `vector_tool.py`, `cloud_platform_server.py` |
| 第 5 步 | 5 个子 Agent 的共同模板和差异化 | 5 个 `*_agent.py` |
| 第 6 步 | 记忆系统怎么让 Agent "记住"用户 | `memory_manager.py`, `preference_extractor.py` |
| 第 7 步 | 前端请求怎么变成 SSE 流式回复 | `chat.py`, `chat_service.py`, `cache.py` |

### 下一步学习建议

**路径 A：深入某个子系统**
- 对 LLM 调用感兴趣 → 研究 `common.py` 的 `_create_llm()` + DashScope 的 Function Calling 机制
- 对知识图谱感兴趣 → 研究 `graph_tool.py` 的 Cypher 生成 + Neo4j 的查询优化
- 对向量检索感兴趣 → 研究 `vector_tool.py` 的 Milvus 索引策略 + Embedding 模型选择

**路径 B：跑起来，改起来**
- 按照 `README.md` 启动系统（需配置 DashScope API Key + Redis + Milvus + Neo4j + MySQL）
- 用 `main.py` 的 CLI 模式逐步调试每个 Agent
- 尝试添加一个新 Agent（比如 `after_sales_agent.py`）并接入图

**路径 C：前端补强（需先学 JS → Vue 3 → TypeScript）**
- 前端代码在 `front/cloud_agent/`，入口是 `App.vue`
- 重点：`components/` 里的业务组件 + `api/` 里的接口封装

---

## 七、常见坑与调试技巧

### 坑 1：Orchestrator 路由错误

**现象**：明明问的是账单问题，却路由到了 ProductAgent。

**排查**：
```python
# 在 orchestrator.py 的 _classify_intent 里加日志
print(f"[Orchestrator] LLM raw output: {decision}")
print(f"[Orchestrator] next_agent: {decision.next_agent}")
```

**原因**：LLM 输出格式不稳定，或 `finops_keywords` 覆盖不全。

**修复**：扩充 `finops_keywords` 列表，或在 system_prompt 里加 few-shot 示例。

---

### 坑 2：MCP 工具调用失败（UserIdInjector 相关）

**现象**：BillingAgent 调 MCP 工具时报 `"user_id required"` 错误。

**排查**：
```bash
# 查看 MCP Server 日志
tail -f logs/mcp_server.log
```

**原因**：`UserIdInjector` 没有正确注入 `user_id`，通常是 `context.user_id` 为空。

**修复**：检查 `chat_service.py` 里调用 Agent 时是否传入了 `user_id`。

---

### 坑 3：记忆系统"记住了"但没用上

**现象**：用户设置了偏好，但下次对话 Agent 没参考。

**排查**：
```python
# 在 chat_service.py 里加日志
print(f"[Memory] preferences loaded: {memory_context}")
```

**原因**：`load_preferences()` 返回空，可能是 Milvus 里没有该用户的偏好，或 `finalize_session()` 没有被调用。

**修复**：检查会话结束时是否调用了 `memory_manager.finalize_session()`。

---

### 坑 4：语义缓存"误命中"

**现象**：用户问"VPC是什么"，返回了之前"云服务器是什么"的缓存结果。

**排查**：降低 L3 的相似度阈值，或打印向量距离：
```python
# cache.py 的 _semantic_cache 里加
print(f"[Cache] L3 distance: {distance}, threshold: {self.cache_threshold}")
```

**修复**：把 `CACHE_THRESHOLD` 从 `0.08` 调小（如 `0.05`），让语义匹配更严格。

---

## 八、架构演进思考（进阶）

当你对这个系统非常熟悉后，可以思考这些演进方向：

### 8.1 当前架构的瓶颈

| 瓶颈 | 原因 | 可能的改进 |
|---|---|---|
| Orchestrator 是单点 | 所有请求都先经过它 | 改成并行路由（同时发给多个 Agent，谁先响应用谁的） |
| LLM 调用次数多 | 每个 Agent 至少 1 次 LLM 调用 | 合并 Agent（如 Product + Recommendation 合成一个） |
| 记忆系统是被动的 | 只在会话结束时提取偏好 | 改成实时提取（每轮对话后异步提取） |

### 8.2 可以加的功能

- **多模态支持**：用户发截图 → 用视觉 LLM 理解图片 → 路由到对应 Agent
- **主动推送**：根据用户偏好 + 运营计划，主动推送优惠信息（需加定时任务）
- **A/B 测试框架**：不同的 prompt 版本，看哪个 Agent 的解决率更高
- **人工接管**：复杂问题自动转人工，并把人工回复存入记忆系统

---

**🎉 恭喜！你已经完成了 cloud_agent 项目的完整学习。**

建议下一步：把项目跑起来，用 CLI 模式（`python -m agent.main`）和实际 LLM 对话，观察每步的中间输出，加深理解。

