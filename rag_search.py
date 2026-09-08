import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import dashscope
from dashscope import Generation
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
load_dotenv()

# ---------------- API Key 设置（在这里直接写，先跑通再改回环境变量） ----------------
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

# ---------------- 配置 ----------------
file_path_list = [
    "knowledge_base/01_basic_info.txt",
    "knowledge_base/02_tech_stack.txt",
    "knowledge_base/03_project_name.txt",
    "knowledge_base/04_data_collection.txt",
    "knowledge_base/05_model_training.txt",
    "knowledge_base/06_fastapi_backend.txt",
    "knowledge_base/07_mysql_storage.txt",
    "knowledge_base/08_streamlit_ui.txt",
    "knowledge_base/09_core_problem.txt",
    "knowledge_base/10_project_gain.txt"
]

doc_id_list = [
    "basic_info_001", "tech_stack_001", "project_name_001",
    "data_collection_001", "model_training_001", "fastapi_backend_001",
    "mysql_storage_001", "streamlit_ui_001", "core_problem_001",
    "project_gain_001"
]

# ---------------- 读取文件 ----------------
def load_text_from_file(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"警告：找不到文件 {filepath}")
        return ""

# ---------------- 加载模型和数据库 ----------------
print("正在加载向量模型，请稍候...")
embed_model = SentenceTransformer("shibing624/text2vec-base-chinese")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="resume_collection_v4")

# ---------------- 入库 ----------------
def save_files_to_chroma(file_list, id_list):
    existing_ids = set(collection.get()["ids"])
    new_ids, new_texts = [], []

    for filepath, docid in zip(file_list, id_list):
        if docid in existing_ids:
            print(f"id {docid} 已存在，跳过")
            continue
        text = load_text_from_file(filepath)
        if text:
            new_ids.append(docid)
            new_texts.append(text)

    if not new_ids:
        print("没有新文档需要入库")
        return

    embeddings = embed_model.encode(new_texts)
    collection.add(documents=new_texts, ids=new_ids, embeddings=embeddings)
    print(f"✅ 新增 {len(new_ids)} 个文档入库")

# ---------------- 检索 ----------------
def search_vector_db(query_text, top_n=3):
    query_embedding = embed_model.encode(query_text)
    result = collection.query(query_embeddings=[query_embedding], n_results=top_n)
    return result["documents"][0], result["distances"][0]


# ---------------- 调用大模型 ----------------
def ask_llm(query, context):
    prompt_system = (
        "你是一个专业的AI面试官。"
        "你现在正在面试一位候选人，请基于他的真实经历进行提问或评价"
        "要求：1. 只基于背景信息回答，不要编造。"
        "2. 用面试官的口吻，给出具体、真实的回答。"
        "3. 如果背景信息里没有相关内容，请诚实说“根据我掌握的信息，暂时无法回答”。"
    )
    prompt_user = f"【候选背景资料】\n{context}\n【用户提问】{query}"

    try:
        response = Generation.call(
            model='qwen-turbo',
            messages=[
                {"role": "system", "content": prompt_system},
                {"role": "user", "content": prompt_user}
            ]
        )

        if response.status_code == 200:
            # 用最保险的方式取值：直接打印整个response，看结构
            print("DEBUG - 完整响应：", response)

            # 方法1：常规取值
            try:
                answer = response.output.text
                return answer
            except Exception:
                pass

            # 方法2：choices取值
            try:
                answer = response.output.choices[0].message.content
                return answer
            except Exception:
                pass

            # 方法3：如果上面都失败，返回原始输出
            return str(response.output)
        else:
            return f"API调用失败：{response.code} - {response.message}"

    except Exception as e:
        return f"程序异常：{e}"

# ---------------- 主程序 ----------------
if __name__ == "__main__":
    save_files_to_chroma(file_path_list, doc_id_list)

    print("\n========== AI面试官已就绪 ==========")
    print("输入问题，AI会基于你的真实经历回答。输入 quit 退出。")

    while True:
        query = input("\n请输入你的问题：").strip()
        if query.lower() in ["quit", "exit", "q", "退出"]:
            print("再见。")
            break
        if not query:
            print("问题不能为空。")
            continue

        docs, dists = search_vector_db(query, top_n=3)
        context = "\n\n".join(docs)
        answer = ask_llm(query, context)

        print("\n===== 检索到的背景 =====")
        print(context)
        print("\n===== AI面试官回答 =====")
        print(answer)