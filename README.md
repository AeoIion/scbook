# SCBook · 专业书智能学习助手

> **Agent + Tool Calling 多跳 RAG + 题库自测 + LLM-as-judge 评测体系**
>
> 在已上线的生产 RAG 框架基础上扩展为面向专业图书的智能学习平台。

---

## 项目背景

本项目是在一套已部署上线的**生产级 RAG 问答系统**（外汇政策智能问答 v1.1.0）基础上，迁移、改造并扩展为面向专业图书的智能学习平台。代码沿用了原系统的混合检索 + 多跳框架，并在其上叠加 **4 大新增能力**：

1. **Agent + Tool Calling 对话流** —— 单 Agent + `search_book` 工具，emergent 多跳；与旧固定多跳 pipeline 并存，运行时开关 A/B 对照
2. **题库自测闭环** —— 4 题型出题（单选 / 多选 / 判断 / 简答），难度只调备料量；接地校验 + 失败重试 + 否定句式独立分支
3. **对话持久化** —— 会话 / 消息 / 来源 / 完整决策与搜索轨迹全量入库，DB → 内存历史回灌
4. **端到端评测体系** —— 150 题回归集 + verifier / judge 双档位 LLM-as-judge，最佳配置达 **145 / 149 = 97% 准确率**

---

## 技术栈

`Python` · `FastAPI` · `PostgreSQL + pgvector` · `RAG` · `Hybrid Retrieval (RRF)`
`Multi-hop` · `Agent / Tool Calling` · `CrossEncoder Rerank` · `jieba`
`DeepSeek (thinking mode)` · `vLLM` · `LLM-as-judge` · `Streaming NDJSON` · `KaTeX` · `Docker`

---

## 目录结构

```
src/                       核心服务代码
├── config.py              统一配置（全部通过环境变量覆盖）
├── main.py                FastAPI 入口
├── api_models.py          请求 / 响应模型
├── conversation/          对话核心
│   ├── agent_flow.py      ★ Agent + Tool Calling 流
│   ├── search_flow.py     旧的固定多跳 pipeline（保留对照）
│   ├── quiz_flow.py       ★ 题库出题与判分
│   ├── persistence.py     ★ 对话持久化
│   ├── router.py          意图路由
│   └── ...
├── knowledge/             检索 / 重排 / 切块
└── utils/

frontend/                  前端（原生 HTML / JS / KaTeX）
eval/                      ★ 端到端评测套件 + 回归集
scripts/                   知识库构建与单测脚本
Dockerfile                 容器化部署
start.sh                   单机启动
requirements.txt           Python 依赖
```

---

## 快速开始

### 1. 准备环境

```bash
pip install -r requirements.txt
cp .env.example .env   # 按需修改 LLM / embedding / pgvector 地址
```

### 2. 启动服务

```bash
./start.sh
# 或 Docker
docker build -t scbook .
docker run -d -p 8770:8770 --env-file .env scbook
```

### 3. 跑评测

```bash
python eval/run_eval.py            # 跑全量 150 题回归集
python eval/run_quiz_eval.py       # 单独跑题库自测链路
```

---

## 注意事项

- 本仓库为**代码演示版**，不包含书本原始素材（章节 Markdown、思维导图等）；如需复现完整功能，需自行准备书本素材并放入 `chapters/` 与 `chapters_explained/`
- 知识库构建、ETL、客户业务相关 prompt 已脱敏；配置中的服务地址默认为 `127.0.0.1`，请按实际部署环境覆盖

---

## License

仅供个人学习与简历展示用途。生产部署请联系作者获取授权。
