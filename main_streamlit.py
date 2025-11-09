### main_streamlit.py
import streamlit as st
import plotly.express as px
import pandas as pd
import sqlite3
import os
import tempfile
from datetime import datetime

# --- src/wante_dash/에서 기능 임포트 ---
import config  # 중앙 설정 임포트
from src.wante_dash.agents.organization_agent import run_organization_agent
from src.wante_dash.pipelines.build_vectorstore import process_pdf
from src.wante_dash.core.database import (
    get_unreviewed_negative_logs,
    mark_log_as_processed,
)
from src.wante_dash.toolkits.cache_toolkit import manually_add_to_cache

# -------------------------------------

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="WanteDash Board For Admin", layout="wide")
st.title("WanteDash Board")


@st.cache_data(ttl=10)
def load_data():
    """Loading data from chat_logs.db"""
    if not os.path.exists(config.LOG_DB_PATH):
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(config.LOG_DB_PATH, timeout=10)
        # (DB 스키마 확인 로직은 원본 streamlit_app.py와 동일)
        df = pd.read_sql_query("SELECT * FROM chat_logs ORDER BY timestamp DESC", conn)
        conn.close()
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except Exception as e:
        st.error(f"로그 DB 로드 실패: {e}")
        return pd.DataFrame()


if st.button("데이터 새로고침"):
    st.cache_data.clear()

df = load_data()

# --- 대시보드 UI ---
if df.empty:
    st.warning(f"아직 저장된 로그가 없습니다. (DB 경로: '{config.LOG_DB_PATH}')")
else:
    # (KPI, 파이 차트, 막대 차트, 데이터프레임 등 UI 로직은 원본과 동일)
    # ...
    pass  # (UI 원본 코드 유지)

# --- 지식 업데이트 기능 ---
st.divider()
st.header("챗봇 지식 관리")
uploaded_file = st.file_uploader(
    "PDF/CSV 파일을 업로드하여 챗봇 지식을 업데이트합니다.", type=["pdf", "csv"]
)

if uploaded_file is not None:
    if st.button(f"'{uploaded_file.name}' 업데이트"):
        if not config.OPENAI_API_KEY:
            st.error("오류: config.py에서 OPENAI_API_KEY를 찾을 수 없습니다.")
        else:
            temp_file_path = None
            final_new_documents = []
            try:
                file_suffix = os.path.splitext(uploaded_file.name)[1]
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=file_suffix
                ) as tmpfile:
                    tmpfile.write(uploaded_file.getvalue())
                    temp_file_path = tmpfile.name

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000, chunk_overlap=200
                )

                if uploaded_file.type == "application/pdf":
                    st.info("PDF 파일 처리 중...")
                    # 파이프라인의 process_pdf 함수 사용
                    new_docs_raw = process_pdf(
                        pdf_path=temp_file_path, media_save_dir=config.MEDIA_SAVE_PATH
                    )
                    # (이하 청크 분리 로직은 원본 streamlit_app.py와 동일)
                    text_docs = [
                        doc for doc in new_docs_raw if doc.metadata["type"] == "text"
                    ]
                    media_docs = [
                        doc
                        for doc in new_docs_raw
                        if doc.metadata["type"] in ["image", "table"]
                    ]
                    new_text_chunks = text_splitter.split_documents(text_docs)
                    final_new_documents = new_text_chunks + media_docs

                elif uploaded_file.type == "text/csv":
                    # (CSV 로직은 원본 streamlit_app.py와 동일)
                    loader = CSVLoader(file_path=temp_file_path, encoding="utf-8-sig")
                    new_docs_raw = loader.load()
                    final_new_documents = text_splitter.split_documents(new_docs_raw)

                if final_new_documents:
                    st.info(
                        f"{len(final_new_documents)} 개의 새 문서를 벡터 DB에 추가합니다."
                    )
                    embedding = OpenAIEmbeddings(model="text-embedding-3-small")
                    vectorstore = Chroma(
                        persist_directory=config.DB_PATH, embedding_function=embedding
                    )
                    vectorstore.add_documents(final_new_documents)
                    st.success(
                        f"'{uploaded_file.name}' 의 문서 {len(final_new_documents)} 개가 DB에 성공적으로 추가 되었습니다."
                    )
                    st.balloons()
                else:
                    st.error("파일에서 처리할 문서를 찾지 못했습니다.")

            except Exception as e:
                st.error(f"파일 처리 중 오류 발생: {e}")
            finally:
                if temp_file_path and os.path.exists(temp_file_path):
                    os.remove(temp_file_path)

# --- Organization AI Agent (보고서 생성) ---
st.divider()
st.header("Organization AI Agent (보고서 생성)")
st.header("Admin-in-the-Loop: 불만족 로그 교정")

# 1. DB에서 검토할 로그 불러오기
try:
    unreviewed_logs_df = get_unreviewed_negative_logs()
except Exception as e:
    st.error(f"불만족 로그를 불러오는 중 오류 발생: {e}")
    unreviewed_logs_df = pd.DataFrame()

if unreviewed_logs_df.empty:
    st.success("🎉 교정이 필요한 불만족 로그가 없습니다.")
else:
    st.info(f"총 {len(unreviewed_logs_df)}개의 불만족 로그가 검토를 기다리고 있습니다.")

    # 2. 각 로그를 순회하며 폼(form) 생성
    for index, row in unreviewed_logs_df.iterrows():
        st.subheader(f"Log ID: {row['id']} (Route: {row['route']})")

        with st.form(key=f"form_{row['id']}"):
            st.info(f"**[질문]**\n{row['question']}")
            st.warning(f"**[봇의 기존 답변]**\n{row['answer']}")

            corrected_answer = st.text_area(
                "**[모범 답변 입력]** (캐시에 저장할 올바른 답변을 입력하세요)",
                height=150,
            )

            # 3. 버튼 (캐시 저장 / 저장 안함)
            col1, col2 = st.columns(2)
            with col1:
                submit_button = st.form_submit_button(label="✅ 이 답변으로 캐시 저장")
            with col2:
                reject_button = st.form_submit_button(
                    label="❌ 캐시 저장 안함 (로그만 처리)"
                )

            # 4. 버튼 클릭 시 로직 처리
            if submit_button:
                if not corrected_answer.strip():
                    st.error("모범 답변을 입력해야 캐시에 저장할 수 있습니다.")
                else:
                    # 4-1. 캐시 저장 로직 실행
                    success = manually_add_to_cache(
                        row["question"], corrected_answer, row["id"]
                    )
                    if success:
                        # 4-2. 로그 처리됨 표시
                        mark_log_as_processed(row["id"])
                        st.success(
                            f"Log {row['id']}가 모범 답변으로 캐시에 저장되었습니다."
                        )
                        st.rerun()  # UI 새로고침
                    else:
                        st.error("캐시 저장 중 오류가 발생했습니다. (콘솔 로그 확인)")

            if reject_button:
                # 4-3. 캐시 저장 없이 '처리됨'으로만 표시
                mark_log_as_processed(row["id"])
                st.info(
                    f"Log {row['id']}를 '처리됨'으로 표시했습니다. (캐시 저장 안함)"
                )
                st.rerun()  # UI 새로고침

today = datetime.now().strftime("%Y-%m-%d")
report_filename = f"{today}_weekly_report.md"
report_task = f"'chat_logs.db'에서 최근 7일간의 모든 로그를 가져와서, 트렌드를 분석하고, 그 결과를 '{report_filename}' 파일 이름으로 저장해줘."
report_file_path = os.path.join(config.REPORT_SAVE_PATH, report_filename)

st.subheader("주간 상담 리포트 (최근 7일)")
st.markdown(f"생성될 파일명: '{report_file_path}'")

if st.button("주간 리포트 생성 시작", type="primary"):
    # 에이전트 실행 함수 호출
    with st.spinner(f"'Organization ai agent'가 리포트를 작성 중입니다..."):
        try:
            final_agent_message = run_organization_agent(
                task_prompt=report_task, thread_id=f"streamlit_report_{today}"
            )
            st.success("에이전트 작업 완료!")
            st.text_area("에이전트 최종 응답:", final_agent_message, height=100)

            if os.path.exists(report_file_path):
                with open(report_file_path, "r", encoding="utf-8") as f:
                    report_content = f.read()
                with st.expander("생성된 리포트 미리보기"):
                    st.markdown(report_content)
                st.download_button(
                    label="리포트(.md) 다운로드",
                    data=report_content,
                    file_name=report_filename,
                    mime="text/markdown",
                )
            else:
                st.error(f"에이전트가 리포트 파일을 생성하지 못했습니다.")
        except Exception as e:
            st.error(f"리포트 생성 중 오류 발생: {e}")
