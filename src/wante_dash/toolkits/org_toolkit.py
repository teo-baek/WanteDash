### src/wante_dash/toolkits/org_toolkit.py
# 기존 organization_tools.py의 일부
import os
import pandas as pd
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# 내부 모듈 임포트
import config
from src.wante_dash.core.database import fetch_logs
from src.wante_dash.prompts import org_prompts


@tool
def get_chat_logs(days_ago: int = 7, route: str = None) -> str:
    """
    Search for logs in 'chat_logs.db' for a specified period (the last N days).
    You cna filter by 'route' (e.g., 'rag', 'counseling').
    The results are returned as a Pandas DataFrame (string) using .to_string().
    """
    print(f"--- Tool: get_chat_logs (days_ago= {days_ago}, route= {route}) 실행 ---")
    df = fetch_logs(days_ago, route)  # DB 로직을 core.database로 위임
    if df.empty:
        return f"There are no '{route or 'all'}' logs for {days_ago} days."
    return df.to_string()


@tool
def analyze_log_trends(logs_string: str) -> str:
    """
    Analyze the log string (DataFrame.to_string()) received via 'get_chat_logs' using LLM.
    It returns the 'Top 5 Most Frequently Asked Questions', 'Major Chat Topics' and 'Satisfaction Summary'.
    """
    print("--- Tool: Run analyze_log_trends ---")
    if not logs_string or "No logs" in logs_string:
        return "No logs to analyze"

    analyzer_llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", org_prompts.ANALYZE_LOG_TRENDS_PROMPT),
            ("user", "Please analyze the following logs: \n\n{logs}"),
        ]
    )
    analysis_chain = prompt | analyzer_llm | StrOutputParser()
    try:
        return analysis_chain.invoke({"logs": logs_string})
    except Exception as e:
        return f"An error occurred while analyzing the log: {e}"


@tool
def save_report_to_markdown(report_content: str, filename: str) -> str:
    """
    Save the completed report (Markdown string) as an .md file in the reports folder.
    Filename example: 'weekly_report_2025-10-26.md'
    """
    print(f"--- Tool: save_report_to_markdown (filename= {filename}) 실행 ---")
    file_path = os.path.join(config.REPORT_SAVE_PATH, filename)

    # config.REPORT_SAVE_PATH는 config에서 이미 생성됨
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        return f"Report saved successfully: {file_path}"
    except Exception as e:
        return f"An error occurred while saving the file: {e}"
