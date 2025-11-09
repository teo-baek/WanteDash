### src/wante_dash/core/database.py
import sqlite3
import json
import pandas as pd
from datetime import datetime, timedelta
import config  # 루트의 config.py 임포트


def setup_database():
    """Create the database and the 'chat_logs' table (if they don't already exist)."""
    conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
    cursor = conn.cursor()
    cursor.execute(
        """
    CREATE TABLE IF NOT EXISTS chat_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME NOT NULL,
        user_name TEXT NOT NULL,
        is_dm BOOLEAN NOT NULL,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        retrieved_context TEXT,
        route TEXT NOT NULL,
        satisfaction INTEGER DEFAULT 0,
        processed_for_cache INTEGER DEFAULT 0
    )
    """
    )
    try:
        cursor.execute("PRAGMA table_info(chat_logs)")
        columns = [col[1] for col in cursor.fetchall()]
        if "processed_for_cache" not in columns:
            cursor.execute(
                "ALTER TABLE chat_logs ADD COLUMN processed_for_cache INTEGER DEFAULT 0"
            )
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()
    print(f"-> 로그 DB '{config.LOG_DB_PATH}' 준비 완료.")


def log_chat(user_name, is_dm, question, answer, retrieved_docs, route):
    """Save chat history to SQLite DB. (include route)"""
    log_id = None
    try:
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        cursor = conn.cursor()
        context_list = (
            [
                {"page_content": doc.page_content, "metadata": doc.metadata}
                for doc in retrieved_docs
            ]
            if retrieved_docs
            else []
        )
        context_str = json.dumps(context_list, ensure_ascii=False)
        cursor.execute(
            "INSERT INTO chat_logs (timestamp, user_name, is_dm, question, answer, retrieved_context, route) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(), user_name, is_dm, question, answer, context_str, route),
        )
        conn.commit()
        log_id = cursor.lastrowid
        conn.close()
        print(f"-> 채팅 로그 저장 완료: (ID: {log_id}, Route: {route})")
    except Exception as e:
        print(f"[오류] 로그 DB 저장 실패: {e}")
    return log_id


def update_satisfaction(log_id: int, score: int):
    """SatisfactionView에서 호출할 DB 업데이트 함수"""
    try:
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE chat_logs SET satisfaction = ? WHERE id = ?", (score, log_id)
        )
        conn.commit()
        conn.close()
        print(f"[만족도] Log ID {log_id} 에 {score} 점 업데이트 완료.")
    except Exception as e:
        print(f"[오류] 만족도 DB 업데이트 실패: {e}")


def fetch_logs(days_ago: int = 7, route: str = None) -> pd.DataFrame:
    """org_toolkit이 사용할 DB 조회 로직"""
    try:
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        start_date = (datetime.now() - timedelta(days=days_ago)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        query = "SELECT timestamp, user_name, route, question, answer, satisfaction FROM chat_logs WHERE timestamp >= ?"
        params = [start_date]
        if route:
            query += " AND route = ?"
            params.append(route)
        df = pd.read_sql_query(query, conn, params=tuple(params))
        conn.close()
        return df
    except Exception as e:
        print(f"An error occurred while searching the DB: {e}")
        return pd.DataFrame()

def get_unreviewed_negative_logs() -> pd.DataFrame:
    """
    Streamlit 대시보드용: 검토가 필요한 불만족 로그(satisfaction = -1, processed_for_cache = 0)를 가져옵니다.
    """
    try:
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        query = """
            SELECT id, timestamp, user_name, question, answer, route
            FROM chat_logs
            WHERE satisfaction = -1 AND processed_for_cache = 0
            ORDER BY timestamp DESC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    except Exception as e:
        print(f"불만족 로그 조회 중 오류 발생: {e}")
        return pd.DataFrame()


def mark_log_as_processed(log_id: int):
    """
    Streamlit 대시보드용: 단일 로그를 '처리 완료(processed_for_cache = 1)'로 표시합니다.
    """
    try:
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE chat_logs SET processed_for_cache = 1 WHERE id = ?", (log_id,)
        )
        conn.commit()
        conn.close()
        print(f"[Admin-in-the-Loop] Log ID {log_id}가 '처리됨'으로 표시되었습니다.")
    except Exception as e:
        print(f"[Error] 단일 로그 처리됨 표시 실패 (ID: {log_id}): {e}")


def mark_logs_as_processed_batch(log_ids: list[int]):
    """
    build_cache.py (자동 캐시 구축)용: 여러 로그를 배치로 '처리 완료' 표시합니다.
    """
    if not log_ids:
        return
    
    try:
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        cursor = conn.cursor()
        cursor.executemany(
            "UPDATE chat_logs SET processed_for_cache = 1 WHERE id = ?",
            [(pid,) for pid in log_ids],
        )
        conn.commit()
        conn.close()
        print(f"[Cache Builder] {len(log_ids)}개의 로그를 배치로 '처리됨' 표시했습니다.")
    except Exception as e:
        print(f"[Error] 로그 배치 처리됨 표시 실패: {e}")