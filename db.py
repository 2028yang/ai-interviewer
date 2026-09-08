import pymysql
import os
from dotenv import load_dotenv
load_dotenv()

DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password":os.getenv("MYSQL_PASSWORD"),
    "charset": "utf8mb4",
    "ssl": {"ssl": False}
}
# 初始化：项目启动执行一次

def create_db_and_table():
    conn = pymysql.connect(**DB_CONFIG)
    try:
        with conn.cursor() as cursor:
            cursor.execute("CREATE DATABASE IF NOT EXISTS ai_interviewer_v2 DEFAULT CHARACTER SET utf8mb4;")
            conn.select_db("ai_interviewer_v2")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS qa_history (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    question TEXT,
                    answer TEXT,
                    created_time DATETIME DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """)
        conn.commit()
    finally:
        conn.close()

#保存问答，频繁调用
def save_qa(user_question, llm_answer):
    conn = pymysql.connect(**DB_CONFIG)
    try:
        conn.select_db("ai_interviewer_v2")
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO qa_history(question, answer) VALUES (%s, %s)",
                (user_question, llm_answer)
            )
        conn.commit()
    finally:
        conn.close()