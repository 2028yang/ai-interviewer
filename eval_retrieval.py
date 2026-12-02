"""检索评测：量化「换 embedding 模型」对 top-k 命中的影响。

为什么单独写这个脚本：
    原来判断「换 text2vec 后检索质量明显提升」只有主观感受（看返回文本对不对）。
    面试被问「怎么量的」就答不上来，所以补一个可复现的小评测。

指标：
    hit@1  排在第一位的文档是不是目标文档
    hit@3  目标文档有没有进前三（项目里 top_n=3）

设计说明：
    - 不 import chromadb，直接在内存里算 L2 距离。
      Chroma 默认 space 是 l2，排序结果和这里一致，少装一个重依赖。
    - 10 个文档、10 道题，一一对应。题目用口语问法，尽量不照抄文档原词，
      否则测的是关键词匹配而不是语义检索。

用法：
    python eval_retrieval.py
"""
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent / "knowledge_base"

DOCS = [
    ("01_basic_info", "01_basic_info.txt"),
    ("02_tech_stack", "02_tech_stack.txt"),
    ("03_project_name", "03_project_name.txt"),
    ("04_data_collection", "04_data_collection.txt"),
    ("05_model_training", "05_model_training.txt"),
    ("06_fastapi_backend", "06_fastapi_backend.txt"),
    ("07_mysql_storage", "07_mysql_storage.txt"),
    ("08_streamlit_ui", "08_streamlit_ui.txt"),
    ("09_core_problem", "09_core_problem.txt"),
    ("10_project_gain", "10_project_gain.txt"),
]

# (问题, 期望命中的文档 id)
CASES = [
    ("你是谁，哪个学校什么专业的？", "01_basic_info"),
    ("你都会哪些技术？", "02_tech_stack"),
    ("你做的这个项目叫什么名字？", "03_project_name"),
    ("训练用的数据是怎么来的？", "04_data_collection"),
    ("模型是怎么训出来的，调了哪些参数？", "05_model_training"),
    ("后端接口那层是怎么做的？", "06_fastapi_backend"),
    ("检测完的结果最后存在哪儿了？", "07_mysql_storage"),
    ("用户操作的那个页面是怎么做的？", "08_streamlit_ui"),
    ("这个项目到底解决了什么问题？", "09_core_problem"),
    ("做完这个项目你收获了什么？", "10_project_gain"),
]

MODELS = [
    ("all-MiniLM-L6-v2（英文模型，初版用的）", "sentence-transformers/all-MiniLM-L6-v2"),
    ("text2vec-base-chinese（换成的中文模型）", "shibing624/text2vec-base-chinese"),
]


def evaluate(model_name: str):
    model = SentenceTransformer(model_name)
    ids = [i for i, _ in DOCS]
    texts = [(BASE / f).read_text(encoding="utf-8").strip() for _, f in DOCS]

    doc_vecs = model.encode(texts)
    q_vecs = model.encode([q for q, _ in CASES])

    hit1 = hit3 = 0
    rows = []
    for (question, target), qv in zip(CASES, q_vecs):
        # Chroma 默认 l2：按欧氏距离平方升序，越小越相似
        dist = ((doc_vecs - qv) ** 2).sum(axis=1)
        order = [ids[i] for i in np.argsort(dist)]
        ok1 = order[0] == target
        ok3 = target in order[:3]
        hit1 += ok1
        hit3 += ok3
        rows.append((question, target, order[:3], ok1, ok3))
    return hit1, hit3, rows


def main():
    n = len(CASES)
    summary = []
    for label, name in MODELS:
        hit1, hit3, rows = evaluate(name)
        summary.append((label, hit1, hit3))
        print(f"\n=== {label} ===")
        print(f"{'问题':<22}{'期望':<20}{'top3 实际':<44}hit@1")
        for q, target, top3, ok1, ok3 in rows:
            flag = "✓" if ok1 else ("△" if ok3 else "✗")
            print(f"{q:<22}{target:<20}{' > '.join(top3):<44}{flag}")
        print(f"hit@1 = {hit1}/{n} = {hit1 / n:.0%}   hit@3 = {hit3}/{n} = {hit3 / n:.0%}")

    print("\n=== 对比 ===")
    for label, hit1, hit3 in summary:
        print(f"{label}: hit@1 {hit1}/{n} ({hit1 / n:.0%})   hit@3 {hit3}/{n} ({hit3 / n:.0%})")


if __name__ == "__main__":
    main()
