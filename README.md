# CloudAgent 企业级智能客服系统

基于 LangGraph 多智能体（Multi-Agent）编排、Milvus 语义缓存与图向量混合检索（Hybrid RAG）的企业级云平台智能客服系统，实现按业务意图自动路由、高频问题毫秒级缓存直返、复杂问题通过专属 Agent 检索增强并调用 MCP 工具链精准解决。

## 技术栈

Python · FastAPI · LangGraph · LangChain · Milvus · Neo4j · Redis · MySQL · MCP (Model Context Protocol) · Qwen

## 系统架构

```
┌───────────────────────────────────────────────┐
│              前端层 (Vue 3 + TypeScript)         │
└───────────────────┬───────────────────────────┘
                    │ HTTP + SSE
┌───────────────────▼───────────────────────────┐
│           服务层 (FastAPI + ChatService)         │
│    ├── SSE 流式响应 (StreamingResponse)          │
│    └── 语义缓存 (Milvus 精确匹配 + 语义检索)      │
└───────────────────┬───────────────────────────┘
                    │ graph.ainvoke(state)
┌───────────────────▼───────────────────────────┐
│         编排层 (LangGraph StateGraph)            │
│    ├── Orchestrator (路由 Agent)                │
│    └── 5 个子 Agent (Product / Billing /        │
│         FinOps / Promotion / Recommendation)    │
└───────────────────┬───────────────────────────┘
                    │ 调工具 / 调 MCP
┌───────────────────▼───────────────────────────┐
│              工具层 (Tool Layer)                 │
│    ├── @tool (同进程: Milvus / Neo4j)           │
│    └── FastMCP (跨进程: 7 个业务工具)            │
└───────────────────┬───────────────────────────┘
                    │ 读写数据
┌───────────────────▼───────────────────────────┐
│             存储层 (Storage Layer)               │
│    Redis (短期记忆) · Milvus (长期偏好+语义缓存)  │
│    Neo4j (知识图谱) · MySQL (业务数据)           │
└───────────────────────────────────────────────┘
```

## 核心特性

- **多 Agent 协作编排**：Orchestrator 统一意图路由，5 个领域专家 Agent 各司其职，通过全局 AgentState 共享跨节点上下文
- **混合检索 (Hybrid RAG)**：Milvus 向量检索 + Neo4j 知识图谱双路召回，兼顾模糊语义与精确属性查询
- **语义缓存**：基于 Milvus 的两级查询（精确匹配 + 向量语义检索），高频问题直接返回缓存，显著降低 LLM 调用
- **MCP 工具化**：基于 FastMCP 协议封装 7 个异构业务工具，UserIdInjector 拦截器实现安全隔离
- **多级记忆系统**：Redis 会话级短期记忆 + Milvus 用户级长期偏好，PreferenceExtractor 异步压缩对话为偏好标签

## 项目结构

```
cloud_agent/
├── agent/                          # Agent 核心逻辑
│   ├── agents/                     # 各 Agent 实现
│   │   ├── orchestrator.py         # 路由 Agent (意图分类)
│   │   ├── product_agent.py        # 产品咨询 Agent
│   │   ├── billing_agent.py        # 账单查询 Agent
│   │   ├── finops_agent.py         # 降本优化 Agent
│   │   ├── promotion_agent.py      # 推广推荐 Agent
│   │   └── recommendation_agent.py # 智能推荐 Agent
│   ├── core/
│   │   ├── workflow/               # LangGraph 图编排
│   │   │   ├── state.py            # AgentState 定义
│   │   │   └── graph_manager.py    # 图构建与条件边
│   │   └── memory/                 # 记忆系统
│   │       ├── memory_manager.py   # 统一调度
│   │       └── preference_extractor.py  # LLM 偏好提取
│   ├── tools/                      # @tool 工具
│   │   ├── vector_tool.py          # Milvus 向量检索
│   │   └── graph_tool.py           # Neo4j 知识图谱
│   ├── mcp_servers/                # MCP Server
│   │   └── cloud_platform_server.py  # 7 个业务工具
│   ├── config/
│   │   └── settings.py             # 全局配置
│   ├── .env                        # 环境变量 (不入库)
│   └── requirements.txt            # Python 依赖
├── app/                            # FastAPI 服务层
│   ├── router/
│   │   └── chat.py                 # SSE 流式接口
│   ├── service/
│   │   └── chat_service.py         # 业务编排
│   ├── infra/
│   │   └── cache.py                # 语义缓存
│   ├── schemas/
│   │   └── chat.py                 # Pydantic 模型
│   └── app_main.py                 # FastAPI 入口
├── front/                          # Vue 3 前端
│   └── cloud_agent/
├── mock_data/                      # 测试数据
├── .env.example                    # 环境变量模板
├── .gitignore
├── learning_guide.md               # 详细技术解析文档
└── README.md
```

## 快速开始

### 环境要求

- Python >= 3.11
- Redis, Milvus, Neo4j, MySQL (建议使用 Docker 部署)
- DashScope API Key (阿里云百炼平台)

### 安装

```bash
# 1. 安装 Python 依赖
pip install -r agent/requirements.txt

# 2. 配置环境变量
cp .env.example agent/.env
# 编辑 agent/.env，填入你的 API Key 和数据库连接信息

# 3. 启动后端服务
python -m app.app_main

# 4. 启动前端 (可选)
cd front/cloud_agent
npm install
npm run dev
```

### CLI 模式测试

不启动 Web 服务，直接通过命令行与 Agent 对话：

```bash
python -m agent.main
```

## Agent 路由说明

| 用户意图 | 路由目标 | 典型问题 |
|---|---|---|
| 产品咨询 | ProductAgent | "云服务器有哪些规格？" |
| 账单查询 | BillingAgent | "我这个月花了多少钱？" |
| 降本优化 | FinOpsAgent | "帮我分析资源使用情况，怎么省钱？" |
| 推广推荐 | PromotionAgent | "帮我生成推广海报" |
| 智能推荐 | RecommendationAgent | "推荐性价比高的云服务器" |

## 详细文档

项目各模块的深度技术解析请参考 [learning_guide.md](./learning_guide.md)，涵盖：

- LangGraph 状态图编排与条件边路由机制
- Orchestrator 双保险路由策略（关键词匹配 + LLM 意图分类）
- @tool vs FastMCP 两种工具调用模式对比
- 多级记忆系统架构（Redis + Milvus + PreferenceExtractor）
- SSE 流式响应与语义缓存实现细节
- 常见坑与调试技巧
