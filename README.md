 # AI面试官
 一个基于RAG的轻量级AI面试陪练系统。

 ## 为什么要做这个轻量级RAG应用项目
 找工作时，我们常常不知道自己的简历差在哪里，也不知道面试官针对简历提问时，自己能不能回答出来。

 这个轻量级RAG应用项目的核心思路是：
 把个人简历和项目经历，做成一个知识库
 AI扮演面试官，基于知识库提问
 如果AI说“根据我掌握的信息，暂时无法回答”，就说明简历里缺了这块内容

 用AI来拷打自己，提前暴露简历和面试准备的盲区。

## 技术栈
 Python
 ChromaDB（向量数据库）
 Sentence‑Transformers（文本向量化）
 通义千问API（大模型）
 FastAPI（后端接口）
 MySQL（问答历史存储）
 Streamlit（前端页面）

## 项目结构
```
knowledge_base/    # 简历和项目经历的txt文件
rag_search.py      # 向量检索 + 大模型调用
main.py            # FastAPI接口
db.py              # MySQL数据库操作
app.py             # Streamlit前端
.env               # 敏感信息（不上传Git）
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

### 3. 启动MySQL
确保本地MySQL已启动，数据库会由代码自动创建。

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
 用户提问 → 向量检索知识库 → 拼接Prompt → 调用通义千问 → 返回AI回答 → 存入MySQL → 历史记录展示

 ## 优化记录
 1. 最初使用英文向量模型 `all‑MiniLM‑L6‑v2` 做中文检索，返回结果不准确。后来换成中文模型 `shibing624/text2vec‑base‑chinese`，检索质量明显提升。

 2. 更换模型后，ChromaDB 报错 `Collection expecting embedding with dimension of 384, got 768`。原因是旧向量数据维度为384，新模型输出维度768。解决方法：删除旧向量库，使用新模型重新入库。

 3. 最初知识库文本较长，检索时容易命中不相关的内容。后来拆分缩短每个txt文档，并且每条文档首句直接给出核心答案，查询准确率大幅提高。

 ## 演示视频

[demo_video/demo.mp4](demo_video/demo.mp4)