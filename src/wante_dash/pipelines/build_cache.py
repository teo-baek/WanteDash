### src/wante_dash/pipelines/build_cache.py
# 기존 build_cache.py
import os
import sqlite3
import time
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# 내부 모듈 임포트
import config
from src.wante_dash.core.database import setup_database, mark_logs_as_processed_batch
from src.wante_dash.toolkits.cache_toolkit import refine_qa_for_cache


def run_cache_builder():
    """
    Read the raw logs from 'chat_logs.db', verify them with LLM (refine_qa_for_cache),
    and then store them in 'Semantic DB' (chromadb_cache).
    """
    print("--- [Cache Builder] 작업 시작 ---")
    start_time = time.time()
    if not config.OPENAI_API_KEY:
        print("[오류] config.py에 OPENAI_API_KEY가 없습니다. 작업을 중단합니다.")
        return

    try:
        print(f"-> '{config.LOG_DB_PATH}' DB 연결 및 스키마 확인...")
        setup_database()
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
    except Exception as e:
        print(f"[오류] 로그 DB({config.LOG_DB_PATH}) 연결 실패: {e}")
        return

    try:
        cursor.execute(
            """
            SELECT id, question, answer FROM chat_logs 
            WHERE processed_for_cache = 0 AND satisfaction = 1 AND route IN ('rag', 'counseling')
            """
        )
        candidate_logs = cursor.fetchall()
    except Exception as e:
        print(f"[오류] 후보 로그 선택 실패: {e}")
        conn.close()
        return

    if not candidate_logs:
        print(
            "-> [결과] 정제할 신규 로그(satisfaction= 1)가 없습니다. 작업을 종료합니다."
        )
        conn.close()
        return

    print(f"-> [필터링 완료] 총 {len(candidate_logs)} 개의 후보 로그 발견.")
    print(f"-> [LLM 정제 시작] 후보 로그를 refine_qa_for_cache 도구로 검증합니다...")

    final_docs_to_cache = []
    processed_ids = []

    for log in candidate_logs:
        log_id, question, answer = log["id"], log["question"], log["answer"]

        # cache_toolkit의 도구 호출
        refined_answer = refine_qa_for_cache(question=question, answer=answer)

        if "REJECT" in refined_answer:
            print(f"    - (ID: {log_id} REJECT.)")
            processed_ids.append(log_id)
        else:
            print(f"    + (ID: {log_id} APPROVE.)")
            doc = Document(
                page_content=question,
                metadata={"answer": refined_answer, "source_log_id": log_id},
            )
            final_docs_to_cache.append(doc)
            processed_ids.append(log_id)

    if final_docs_to_cache:
        try:
            print(
                f"-> [저장] 총 {len(final_docs_to_cache)} 개의 정제된 문서를 '{config.CACHE_DB_PATH}'에 저장합니다."
            )
            embedding = OpenAIEmbeddings(model="text-embedding-3-small")
            vectorstore = Chroma(
                persist_directory=config.CACHE_DB_PATH,
                embedding_function=embedding,
            )
            vectorstore.add_documents(final_docs_to_cache)
            print("->  'Semantic DB' 저장 완료")
        except Exception as e:
            print(f"[오류] Semantic DB 저장 실패: {e}")
            conn.close()
            return
    else:
        print("-> [저장] LLM 정제 결과, 캐시에 저장할 유효한 문서가 없습니다.")

    if processed_ids:
        try:
            print(
                f"-> [Labeling] Update {len(processed_ids)} logs that have been processed to processed_for_cache = 1."
            )
            # [수정 전]
            # cursor.executemany(
            #     "UPDATE chat_logs SET processed_for_cache= 1 WHERE id = ?",
            #     [(pid,) for pid in processed_ids],
            # )
            # conn.commit()

            # [수정 후]
            mark_logs_as_processed_batch(processed_ids)

        except Exception as e:
            print(f"[Error] Labeling (DB_UPDATE) failed: {e}")

    conn.close()
    end_time = time.time()
    print(
        f"--- [Cache Builder] 작업 완료 (총 소요 시간: {end_time - start_time:.2f} 초) ---"
    )


if __name__ == "__main__":
    run_cache_builder()
