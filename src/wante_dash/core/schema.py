### src/wante_dash/core/schema.py
from typing import TypedDict, Annotated, List
from langgraph.graph.message import add_messages
from langchain_core.documents import Document


# organization_agent용 상태
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# rag_agent용 상태
class GraphState(TypedDict):
    question: str
    route: str
    context: List[Document]
    answer: str
    messages: Annotated[list, add_messages]
    rag_answer: str
    web_search_results: str
