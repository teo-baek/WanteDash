from langchain_core.messages import HumanMessage, AIMessage


def format_docs(docs):
    """Converts the searched document into a prompt string."""
    context_str = ""
    for doc in docs:
        doc_type = doc.metadata.get("type", "text")
        context_str += f"--- [Reference materail (Type: {doc_type}, Page: {doc.metadata.get('page')})] ---\n"
        context_str += doc.page_content + "\n\n"
    return context_str.strip()


def format_chat_history(messages: list):
    """Format chat history into a string for the rewriter prompt."""
    if not messages:
        return ""
    buffer = ""
    for message in messages:
        if isinstance(message, HumanMessage):
            buffer += f"Human: {message.content}\n"
        elif isinstance(message, AIMessage):
            buffer += f"AI: {message.content}\n"
    return buffer.strip()
