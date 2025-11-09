### src/wante_dash/agents/organization_agent.py
# 기존 organization_agent.py
from datetime import datetime
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# 내부 모듈 임포트
import config
from src.wante_dash.core.schema import AgentState
from src.wante_dash.toolkits import org_toolkit  # 툴킷 임포트

# 툴킷에서 도구 리스트 가져오기
tools = [
    org_toolkit.get_chat_logs,
    org_toolkit.analyze_log_trends,
    org_toolkit.save_report_to_markdown,
]
tool_node = ToolNode(tools)


def create_organization_agent():
    print("--- Initialize 'Organization ai agent' ---")
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState):
        """Call LLM to decide what to do next"""
        print("--- Node: agent_node (Call LLM) ---")
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    organization_agent = workflow.compile()
    print("'Organization ai agent' Compilation complete.")
    return organization_agent


def run_organization_agent(task_prompt: str, thread_id: str) -> str:
    """Run the Organization Agent with the specified task_prompt and thread_id."""
    if not config.OPENAI_API_KEY:
        return "[error] OPENAI_API_KEY is not in config.py."

    agent = create_organization_agent()

    # (프롬프트는 org_prompts.py에서 가져오거나,
    #  streamlit 앱에서 직접 주입하는 것이 더 유연하므로 여기서는 원본 유지)
    initial_messages = [
        SystemMessage(
            content="""#You must write the report in Korean.
         You are the 'Organization AI Agent' analyzing the logs of 'WanteDash'.
         To accomplish the Supervisor's objectives, you must perform the following steps in order, and only once each.
         **[Task Sequence]**
         1. Call the get_chat_logs tool to retrieve logs for the requested period.
         2. Call the analyze_log_trends tool to analyze the logs received in step 1.
         3. Call the save_report_to_markdown tool to save the analysis results received in step 2 to a file.
         **[Termination Condition]**
         If the save_report_to_markdown tool returns the message Report saved successfully...", your task is perfectly complete. After this, **never, under any circumstances, call any tool again.**
         Your sole and final task is to respond to the user with just one line: "All tasks completed."
        """
        ),
        HumanMessage(content=task_prompt),
    ]

    events = agent.stream(
        {"messages": initial_messages},
        config={"recursion_limit": 10, "configurable": {"thread_id": thread_id}},
    )

    final_response_content = "The agent failed to generate a final response."
    for event in events:
        if "messages" in event:
            event["messages"][-1].pretty_print()
            final_response_content = event["messages"][-1].content
    return final_response_content


# (if __name__ == "__main__" 테스트 코드는 원본 organization_agent.py와 동일하게 유지)
