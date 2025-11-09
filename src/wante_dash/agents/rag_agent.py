### src/wante_dash/agents/rag_agent.py
import os
import sqlite3
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import RunnableConfig

# --- [수정됨] ---
# SystemMessage는 현재 사용되지 않으므로 제거하거나, Document 임포트 추가
from langchain_core.documents import Document

# --- [수정됨] ---
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

# 내부 모듈 임포트
import config
from src.wante_dash.core.schema import GraphState
from src.wante_dash.utils.formatting import format_chat_history
from src.wante_dash.toolkits import rag_toolkit


def create_langgraph_chain():
    """Assemble the tools to create a 3-Way routing graph"""
    print("--- RAG 핵심 로직 초기화 ---")
    if not config.TAVILY_API_KEY:
        print("[경고] TAVILY_API_KEY가 config.py에 없습니다.")

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    # RAG retriever
    if not os.path.exists(config.DB_PATH):
        raise FileNotFoundError(f"Not found vectorDB. '{config.DB_PATH}'")
    rag_vectorstore = Chroma(
        persist_directory=config.DB_PATH, embedding_function=embedding
    )
    rag_retriever = rag_vectorstore.as_retriever(
        search_type="similarity", search_kwargs={"k": 5}
    )

    # Semantic Cache retriever
    cache_retriever = None
    if os.path.exists(config.CACHE_DB_PATH):
        print(f"-> Semantic DB ({config.CACHE_DB_PATH}) 로드 중...")
        try:
            cache_vectorstore = Chroma(
                persist_directory=config.CACHE_DB_PATH, embedding_function=embedding
            )
            if cache_vectorstore.get(limit=1)["ids"]:
                cache_retriever = cache_vectorstore.as_retriever(
                    search_type="similarity_score_threshold",
                    search_kwargs={"score_threshold": 0.95, "k": 1},
                )
                print("-> Semantic DB 로드 완료.")
            else:
                print("-> [경고] Semantic DB가 비어있어 캐시를 건너뜁니다.")
        except Exception as e:
            print(f"[오류] Semantic DB 로드 중 오류 발생: {e}.")
    else:
        print(f"-> [경고] 'Semantic DB' ({config.CACHE_DB_PATH})를 찾을 수 없습니다.")

    # 툴킷에서 체인(도구) 가져오기
    question_rewriter_tool = rag_toolkit.create_question_rewriter_chain(llm)
    question_router_tool = rag_toolkit.create_router_chain(llm)
    rag_answer_tool = rag_toolkit.create_rag_chain(llm)
    counseling_tool = rag_toolkit.create_counseling_chain(llm)
    web_search_tool = rag_toolkit.create_web_search_chain(llm)
    chit_chat_tool = rag_toolkit.create_chit_chat_chain(llm)
    critique_rag_tool = rag_toolkit.create_critique_chain(llm)
    synthesis_tool = rag_toolkit.create_synthesis_chain(llm)

    # --- 그래프 노드 함수 정의 ---
    def cache_check_node(state: GraphState, config: RunnableConfig):
        print("--- Node: cache_check_node ---")
        if cache_retriever is None:
            print("-> 'Semantic DB'가 없어 캐시를 건너뜁니다.")
            question = state["messages"][-1].content
            return {"route": "continue", "question": question}

        question = state["messages"][-1].content
        cached_docs = cache_retriever.invoke(question, config)
        if cached_docs:
            print(f"-> [Cache Hit] Semantic DB에서 답변을 반환합니다.")
            cached_answer = cached_docs[0].metadata["answer"]
            return {
                "answer": cached_answer,
                "route": "cache",
                "messages": [("ai", cached_answer)],
            }
        else:
            print("-> [Cache Miss] route로 이동.")
            return {"route": "continue", "question": question}

    def router_question(state: GraphState, config: RunnableConfig):
        print("--- Node: route_question ---")
        question = state["messages"][-1].content
        route = question_router_tool.invoke({"question": question}, config)
        route_decision = "chit_chat"
        if "rag" in route.lower():
            route_decision = "rag"
        elif "counseling" in route.lower():
            route_decision = "counseling"
        elif "web_search" in route.lower():
            route_decision = "web_search"
        print(f"-> Route determined: {route_decision}")
        return {"route": route_decision, "question": question}

    def rag_node(state: GraphState, config: RunnableConfig):
        print("--- Node: rag_node ---")
        messages, original_question = state["messages"], state["question"]
        question_to_use = original_question

        # --- [수정됨] ---
        # rag_node 내부의 *모든* 잠재적 오류 (rewriter, retriever, answer_tool)를
        # 하나의 try...except 블록으로 감싸서,
        # 그래프 전체가 중단되는 것을 방지합니다.
        try:
            if len(messages) > 1:
                print("-> 대화 기록 발견. 질문 재구성 중...")
                rewritten_question = question_rewriter_tool.invoke(
                    {"messages": messages}, config
                )
                print(f"-> 재구성 된 질문: {rewritten_question}")
                question_to_use = rewritten_question

            print(f"-> '{question_to_use}' (으)로 문서 검색...")
            retrieved_results = rag_retriever.invoke(question_to_use, config)

            # 유효한 Document 객체만 필터링
            if retrieved_results and isinstance(retrieved_results, list):
                # (1단계에서 제안한 formatting.py의 doc.page_content 수정이 필요합니다)
                context_docs = [
                    doc for doc in retrieved_results if isinstance(doc, Document)
                ]
            else:
                context_docs = []

            # 필터링된 context_docs가 비어있는지 다시 확인
            if not context_docs:
                print("-> 유효한 문서를 찾지 못했습니다. RAG 실패 처리.")
                fail_answer = "참고 문서에 해당 정보가 없습니다."
                return {
                    "context": [],
                    "rag_answer": fail_answer,
                    "messages": [("ai", fail_answer)],
                }

            # context_docs가 유효하므로 LLM 호출
            # (만약 formatting.py 수정이 안 됐다면, 여기서 AttributeError 발생)
            answer = rag_answer_tool.invoke(
                {"question": question_to_use, "context": context_docs}, config
            )
            return {
                "context": context_docs,
                "rag_answer": answer,
                "messages": [("ai", answer)],
            }

        except Exception as e:
            # --- [핵심 수정] ---
            # rag_node에서 발생하는 *모든* 예외(AttributeError, API Error 등)를 여기서 잡습니다.
            print(f" [치명적 오류] RAG Node 실행 중 예외 발생")
            print(f"[오류 상세] {e}")

            # 그래프가 중단되지 않도록, '실패' 상태를 check_rag_answer로 넘깁니다.
            error_answer = "정보가 없습니다."  # RAG 프롬프트의 실패 응답과 일치
            return {
                "context": [],
                "rag_answer": error_answer,
                "messages": [("ai", error_answer)],
            }

    def counseling_node(state: GraphState, config: RunnableConfig):
        print("--- Node: counseling_node ---")
        response = counseling_tool.invoke({"messages": state["messages"]}, config)
        answer = response["messages"][-1].content
        return {"answer": answer, "messages": [("ai", answer)]}

    def chit_chat_node(state: GraphState, config: RunnableConfig):
        print("--- Node: chit_chat_node ---")
        messages_str = format_chat_history(state["messages"])
        answer = chit_chat_tool.invoke({"messages": messages_str}, config)
        return {"answer": answer, "messages": [("ai", answer)]}

    def critique_rag_answer(state: GraphState, config: RunnableConfig):
        """RAG 답변을 평가하여 다음 경로를 결정합니다."""
        print("--- Node: critique_rag_answer ---")
        question = state["question"]
        rag_answer = state["rag_answer"]

        decision = critique_rag_tool.invoke(
            {"question": question, "rag_answer": rag_answer}, config
        )

        if "Needs_Web" in decision:
            print("-> RAG 결과 불충분. 웹 검색 필요.")
            return {"web_search_results": ""}  # 웹 검색 노드로 가기 전 초기화
        elif "Fail" in decision:
            print("-> RAG 실패. 웹 검색 필요.")
            return {"web_search_results": ""}  # 웹 검색 노드로 가기 전 초기화
        else:  # "Sufficient"
            print("-> RAG 결과 충분함. 웹 검색 건너뜀.")
            return {"web_search_results": "N/A"}  # 웹 검색 안 함 플래그

    def web_search_node(state: GraphState, config: RunnableConfig):
        """웹 검색을 수행하고 결과를 'web_search_results'에 저장합니다."""
        print("--- Node: web_search_node (Hybrid) ---")

        # 더 나은 검색을 위해 RAG 답변도 함께 제공
        hybrid_query = f"{state['question']} (Context: {state['rag_answer']})"

        response = web_search_tool.invoke(
            {"messages": [("user", hybrid_query)]}, config
        )
        web_results = response["messages"][-1].content

        return {"web_search_results": web_results}

    # --- [3단계 신규 노드] ---
    def synthesis_node(state: GraphState, config: RunnableConfig):
        """RAG와 웹 검색 결과를 종합하여 최종 답변을 만듭니다."""
        print("--- Node: synthesis_node ---")
        question = state["question"]
        rag_answer = state["rag_answer"]
        web_results = state["web_search_results"]

        final_answer = synthesis_tool.invoke(
            {
                "question": question,
                "rag_answer": rag_answer,
                "web_search_results": web_results,
            },
            config,
        )

        # 최종 답변을 'answer'와 'messages'에 저장
        return {"answer": final_answer, "messages": [("ai", final_answer)]}

    # --- [3단계 조건부 엣지 함수] ---
    def decide_to_search(state: GraphState):
        """critique 노드의 결과에 따라 경로를 분기합니다."""
        if state["web_search_results"] == "N/A":  # 'Sufficient' 판정 시
            return "skip_web_search"
        else:
            return "do_web_search"  # 'Needs_Web' 또는 'Fail' 판정 시

    # --- 그래프 조립 ---
    print("--- LangGraph 조립 시작 ---")
    workflow = StateGraph(GraphState)
    workflow.add_node("cache_checker", cache_check_node)
    workflow.add_node("router", router_question)
    workflow.add_node("rag_agent_node", rag_node)
    workflow.add_node("critique_rag_answer", critique_rag_answer)
    workflow.add_node("web_search_node", web_search_node)
    workflow.add_node("synthesis_node", synthesis_node)
    workflow.add_node("counseling_agent_node", counseling_node)
    workflow.add_node("chit_chat_agent_node", chit_chat_node)
    # workflow.add_node("check_rag_answer", check_rag_answer)

    workflow.set_entry_point("cache_checker")

    workflow.add_conditional_edges(
        "cache_checker",
        lambda state: state["route"],
        {"cache": END, "continue": "router"},
    )
    workflow.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {
            "rag": "rag_agent_node",
            "counseling": "counseling_agent_node",
            "web_search": "web_search_node",
            "chit_chat": "chit_chat_agent_node",
        },
    )

    # --- [수정됨] ---
    # `rag_agent_node` 다음에는 *항상* `check_rag_answer` 노드가 와야 합니다.
    # 따라서 `add_conditional_edges` (조건부)를 삭제하고,
    # `add_edge` (무조건)만 남겨서 로직을 명확하게 합니다.
    # 이것이 `KeyError: 'next'` 오류의 근본적인 해결책입니다.

    # workflow.add_edge("rag_agent_node", "check_rag_answer")

    # [삭제됨] - 아래 라인이 KeyError: 'next'의 원인이므로 삭제합니다.
    # workflow.add_conditional_edges(
    #     "rag_agent_node",
    #     lambda state: state["next"],
    #     {"check_answer": "check_rag_answer", "end": END},
    # )
    # --- [수정 완료] ---
    workflow.add_edge("rag_agent_node", "critique_rag_answer")

    workflow.add_conditional_edges(
        "critique_rag_answer",
        decide_to_search,
        {
            "do_web_search": "web_search_node",  # 웹 검색 수행
            "skip_web_search": "synthesis_node",  # 웹 검색 건너뛰고 종합
        },
    )

    workflow.add_edge("web_search_node", "synthesis_node")

    workflow.add_edge("synthesis_node", END)

    workflow.add_edge("counseling_agent_node", END)
    workflow.add_edge("chit_chat_agent_node", END)

    conn = sqlite3.connect(config.CONVERSATION_DB_PATH, check_same_thread=False)
    memory = SqliteSaver(conn=conn)
    langgraph_chain = workflow.compile(checkpointer=memory)
    print("Complete LangGraph Compile")
    return langgraph_chain
