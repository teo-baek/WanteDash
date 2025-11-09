### src/wante_dash/toolkits/rag_toolkit.py
# 기존 tools.py의 로직
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langgraph.prebuilt.chat_agent_executor import create_tool_calling_executor
from langchain_tavily import TavilySearch

# 내부 모듈 임포트
from src.wante_dash.utils.formatting import format_docs, format_chat_history
from src.wante_dash.prompts import rag_prompts


def create_question_rewriter_chain(llm: ChatOpenAI):
    """create a 'Question Rewriter' tool"""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                rag_prompts.REWRITER_PROMPT_TEMPLATE.split("---")[0],
            ),  # 시스템 프롬프트 부분
            MessagesPlaceholder(variable_name="messages_history"),
            (
                "user",
                rag_prompts.REWRITER_PROMPT_TEMPLATE.split("---")[1],
            ),  # 유저 프롬프트 부분
        ]
    )

    def _split_messages(inputs: dict):
        messages = inputs.get("messages", [])
        if not messages:
            return {"messages_history": [], "chat_history": "", "question": ""}
        question = messages[-1].content
        history_messages = messages[:-1]
        chat_history = format_chat_history(history_messages)
        return {
            "messages_history": history_messages,
            "chat_history": chat_history,
            "question": question,
        }

    rewriter_chain = RunnableLambda(_split_messages) | prompt | llm | StrOutputParser()
    return rewriter_chain


def create_router_chain(llm: ChatOpenAI):
    """Create a 'Router Tool'"""
    prompt = ChatPromptTemplate.from_template(rag_prompts.ROUTER_PROMPT_TEMPLATE)
    return prompt | llm | StrOutputParser()


def create_rag_chain(llm: ChatOpenAI):
    """Create 'a RAG Tool'"""
    prompt = ChatPromptTemplate.from_template(rag_prompts.RAG_PROMPT_TEMPLATE)
    rag_answer_chain = (
        {
            "context": RunnableLambda(lambda x: format_docs(x["context"])),
            "question": RunnableLambda(lambda x: x["question"]),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_answer_chain


def create_counseling_chain(llm: ChatOpenAI):
    """Create 'a Consulting Tool'"""
    tavily_tool = TavilySearch(max_results=3)
    tools = [tavily_tool]
    llm_with_tools = llm.bind_tools(tools)
    counseling_agent_executor = create_tool_calling_executor(llm_with_tools, tools)
    return counseling_agent_executor


def create_web_search_chain(llm: ChatOpenAI):
    """Create a "Web Search Tool" """
    tavily_tool = TavilySearch(max_results=3)
    tools = [tavily_tool]
    llm_with_persona = llm.bind_tools(tools)
    web_search_agent_executor = create_tool_calling_executor(llm_with_persona, tools)
    return web_search_agent_executor


def create_chit_chat_chain(llm: ChatOpenAI):
    """Daily Conversation Tool'"""
    prompt = ChatPromptTemplate.from_template(rag_prompts.CHIT_CHAT_PROMPT_TEMPLATE)
    return prompt | llm | StrOutputParser()


def create_critique_chain(llm: ChatOpenAI):
    """Create a 'RAG Critique Tool'"""
    prompt = ChatPromptTemplate.from_template(rag_prompts.CRITIQUE_RAG_PROMPT)
    return prompt | llm | StrOutputParser()


def create_synthesis_chain(llm: ChatOpenAI):
    """Create a 'Synthesis Tool'"""
    prompt = ChatPromptTemplate.from_template(rag_prompts.SYNTHESIS_PROMPT)
    return prompt | llm | StrOutputParser()
