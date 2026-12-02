from fastapi import FastAPI
from pydantic import BaseModel
from rag_search import ask_llm,search_vector_db
from db import save_qa,create_db_and_table
# 创建FastAPI实例
app = FastAPI(title="AI面试官RAG接口")
@app.on_event("startup")
def startup():
    create_db_and_table()

# 请求体模型，接收前端传递的question
class AskRequest(BaseModel):
    question: str
# --------------------------------------------------------------------------

# 根路径GET接口
@app.get("/")
async def root():
    return {"message": "AI面试官API已就绪"}

# POST问答接口 /ask
@app.post("/ask")
async def ask_api(req: AskRequest):
    # 1、拿到前端传入的问题
    user_question = req.question
    # 2、向量库检索获取上下文，top_n固定为3
    # 注意：search_vector_db 返回的是 (documents, distances) 两个值，必须解包，
    # 否则整个元组会被塞进 prompt，模型看到的是 "(['文本1',...],[0.31,...])" 这种 repr
    docs, _dists = search_vector_db(user_question, top_n=3)
    context = "\n\n".join(docs)
    # 3、将问题+检索上下文传入大模型
    llm_answer = ask_llm(user_question, context)
    # 4、返回指定格式JSON
    save_qa(user_question, llm_answer)
    return {"answer": llm_answer}


# 启动入口
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)