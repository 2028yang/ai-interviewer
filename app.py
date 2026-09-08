from db import DB_CONFIG
import streamlit as st
import requests
import pymysql
from dotenv import load_dotenv
load_dotenv()
# ---------------------- 配置信息，根据自己情况修改 ----------------------
# FastAPI后端地址
API_URL = "http://127.0.0.1:8000/ask"
# 从mysql读取历史问答记录
def get_history_qa():
    conn = pymysql.connect(**DB_CONFIG)
    cur = conn.cursor()
    conn.select_db("ai_interviewer_v2")
    # 从qa_history表读取，按时间倒序，最新记录在最上面
    cur.execute("SELECT question, answer, created_time FROM qa_history ORDER BY id DESC;")
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

# 向FastAPI发送请求，获取AI回答
def call_fastapi(question):
    # 请求json格式
    payload = {"question": question}
    try:
        res = requests.post(API_URL, json=payload)
        if res.status_code == 200:
            return res.json()["answer"]
        else:
            return f"接口错误，状态码：{res.status_code}"
    except Exception as e:
        return f"连接后端失败！{str(e)}"

# ---------------------- Streamlit页面渲染开始 ----------------------
st.title("AI面试官")

# 创建文本输入框
# 用session_state管理输入框内容
user_input = st.text_input( "请输入你的问题：")
# 创建发送按钮
send_btn = st.button("发送")

# 点击发送按钮执行逻辑
if send_btn:
    if user_input.strip() == "":
        st.warning("问题不能为空！")
    else:
        with st.spinner("AI正在思考..."):
            ai_answer = call_fastapi(user_input)
        st.success("AI回答：")
        st.write(ai_answer)

st.divider()
st.subheader("📜历史问答记录")
history_list = get_history_qa()
if len(history_list) == 0:
    st.info("暂无历史记录")
else:
    for q,a,t in history_list:
        st.markdown(f"**用户：**{q}")
        st.markdown(f"**AI：**{a}")
        st.markdown(f"🕒 {t}")
        st.markdown("---")
