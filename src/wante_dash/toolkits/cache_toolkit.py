### src/wante_dash/toolkits/cache_toolkit.py
# 기존 organization_tools.py의 refine_qa_for_cache만 분리
import config
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# 내부 모듈 임포트
from src.wante_dash.prompts import org_prompts


def refine_qa_for_cache(question: str, answer: str) -> str:
    """
    (캐시 구축 스크립트 전용)
    LLM을 사용해 주어진 Q&A 쌍을 분석하여 Semantic Cache에 저장할 가치가 있는지 평가합니다.
    - Q&A가 고품질이고, 완전하며, 재사용 가능하면 '정제된 답변'을 반환합니다.
    - Q&A가 저품질(예: 농담, 단순 인사, 불완전)이면 'REJECT' 문자열을 반환합니다.
    """
    print(f"---Tool: refine_qa_for_cache (Q: {question[:30]}...) ---")
    try:
        refine_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        prompt = ChatPromptTemplate.from_template(org_prompts.REFINE_QA_PROMPT)
        refine_chain = prompt | refine_llm | StrOutputParser()
        return refine_chain.invoke({"question": question, "answer": answer})
    except Exception as e:
        print(f"[Error] refine_qa_for_cache 실행 중 오류: {e}")
        return "REJECT"


def manually_add_to_cache(question: str, answer: str, log_id: int):
    """
    (Admin-in-the-Loop 전용)
    관리자가 수정한 모범 답변(Q&A)을 즉시 Semantic Cache DB에 저장합니다.
    LLM 검증(refine_qa_for_cache)을 건너뜁니다.
    """
    print(f"--- [Admin-in-the-Loop] Caching Log ID: {log_id} ---")
    try:
        doc = Document(
            page_content=question,
            metadata={"answer": answer, "source_log_id": log_id},
        )
        embedding = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = Chroma(
            persist_directory=config.CACHE_DB_PATH, embedding_function=embedding
        )
        vectorstore.add_documents([doc])
        print(f"-> Log ID {log_id}의 모범 답변을 'Semantic DB'에 저장했습니다.")
        return True
    except Exception as e:
        print(f"[Error] 수동 캐시 저장 실패 (ID: {log_id}): {e}")
        return False
