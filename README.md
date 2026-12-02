# AI面试官

一个基于 RAG 的轻量级 AI 面试陪练系统。

## 为什么要做这个轻量级 RAG 应用项目

找工作时，我们常常不知道自己的简历差在哪里，也不知道面试官针对简历提问时，自己能不能回答出来。

这个轻量级 RAG 应用项目的核心思路是：

- 把个人简历和项目经历，做成一个知识库
- AI 扮演面试官，基于知识库提问
- 如果 AI 说"根据我掌握的信息，暂时无法回答"，就说明简历里缺了这块内容

用 AI 来拷打自己，提前暴露简历和面试准备的盲区。

## 技术栈

- Python
- ChromaDB（向量数据库）
- Sentence-Transformers（文本向量化）
- 通义千问 API（大模型）
- FastAPI（后端接口）
- MySQL（问答历史存储）
- Streamlit（前端页面）

## 项目结构

```
knowledge_base/      # 简历和项目经历的 txt 文件（10 段语义块）
rag_search.py        # 向量检索 + 大模型调用
eval_retrieval.py    # 检索评测：量化换 embedding 模型的效果
main.py              # FastAPI 接口
db.py                # MySQL 数据库操作
app.py               # Streamlit 前端
.env                 # 敏感信息（不上传 Git）
```

## 如何运行

### 1. 配置环境变量

创建 `.env` 文件，写入：

```env
MYSQL_PASSWORD=MySQL密码
DASHSCOPE_API_KEY=通义千问API Key
```

### 2. 安装依赖

```bash
pip install chromadb sentence-transformers dashscope fastapi uvicorn pymysql streamlit python-dotenv
```

### 3. 启动 MySQL

确保本地 MySQL 已启动，数据库会由代码自动创建。

### 4. 启动后端

```bash
uvicorn main:app --reload
```

### 5. 启动前端

新开一个终端执行：

```bash
streamlit run app.py
```

### 6. 使用

浏览器打开 http://localhost:8501，输入问题，点击发送。

## 核心流程

用户提问 → 向量检索知识库 → 拼接 Prompt → 调用通义千问 → 返回 AI 回答 → 存入 MySQL → 历史记录展示

## 检索评测

"换模型后检索变好了"不能靠感觉，所以补了一个可复现的小评测：10 段文档、10 道口语问法一一对应（题目尽量不照抄原文，避免测成关键词匹配），看目标文档有没有进 top3。

```bash
python eval_retrieval.py
```

| embedding 模型 | hit@1 | hit@3 |
|---|---|---|
| `all-MiniLM-L6-v2`（英文，初版） | 4/10（40%） | 5/10（50%） |
| `text2vec-base-chinese`（换成的中文模型） | 5/10（50%） | **9/10（90%）** |

**结论**：top3 命中从 50% 提到 90%，但 hit@1 只从 40% 到 50% —— **排第一仍不稳**，说明"检索到"不等于"排得准"。下一步要么给每段加标题增强区分度，要么加 rerank。

唯一漏召回的题是「训练用的数据是怎么来的」，top3 全是 `06_fastapi_backend / 10_project_gain / 05_model_training`，正确答案 `04_data_collection` 没进来。原因是"数据"这个词在 04（拍摄标注）、05（数据集 yaml）、10（掌握流程）里都出现，纯向量相似度分不开 —— 这类问题需要关键词兜底，和我另一个 NL2SQL 项目里"关键词召回 + 依赖表展开"是同一个思路。

## 优化记录

1. 最初使用英文向量模型 `all-MiniLM-L6-v2` 做中文检索，返回结果不准确。换成中文模型 `shibing624/text2vec-base-chinese` 后，10 题评测的 top3 命中从 5/10 提到 9/10（数据见上一节）。

2. 更换模型后，ChromaDB 报错 `Collection expecting embedding with dimension of 384, got 768`。原因是旧向量数据维度为 384，新模型输出维度 768。解决方法：删除旧向量库，使用新模型重新入库。

3. 最初知识库文本较长，检索时容易命中不相关的内容。后来拆分缩短每个 txt 文档，并且每条文档首句直接给出核心答案，查询准确率大幅提高。

## 演示视频

[demo_video/demo.mp4](demo_video/demo.mp4)
