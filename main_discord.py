import discord
import os
import config

from src.wante_dash.agents.rag_agent import create_langgraph_chain
from src.wante_dash.core.database import setup_database, log_chat
from src.wante_dash.ui.discord_views import MediaRequestView, SatisfactionView

# Check your API KEY
if not config.OPENAI_API_KEY:
    print("[Start Error] 'OPENAI_API_KEY' is not set in config.py.")
    exit()
if not config.DISCORD_TOKEN:
    print("[Start Error] 'DISCORD_TOKEN' is not set in config.py")
    exit()

# Preparing the LangGraph chain
try:
    langgraph_chain = create_langgraph_chain()
    setup_database()
except FileNotFoundError as e:
    print(f"[Start Error] {e}")
    exit()
except Exception as e:
    print(f"[Start Error] Fatal error loading RAG chain: {e}")
    exit()

# Discord bot client definition
intents = discord.Intents.default()
intents.message_content = True


class WanteDashBot(discord.Client):
    async def on_ready(self):
        print(f"Bot ready! You are logged in as {self.user}.")
        print("--- The bot waits for a DM or channel mention. ---")

    async def on_message(self, message):
        if message.author == self.user:
            return

        is_dm = message.guild is None
        mentioned_in_channel = False if is_dm else self.user.mentioned_in(message)

        if not (is_dm or mentioned_in_channel):
            return

        question = (
            message.content.strip()
            if is_dm
            else message.content.replace(f"<@{self.user.id}>", "").strip()
        )

        if not question:
            await message.channel.send("안녕하세요! 질문을 입력해주세요.")
            return

        print(f"-> Calling LangGraph...")
        await message.channel.typing()

        try:
            config = {"configurable": {"thread_id": f"discord_{message.author.id}"}}
            inputs = {"messages": [("user", question)]}

            final_state = langgraph_chain.invoke(inputs, config=config)

            text_answer = final_state.get(
                "answer", "죄송합니다. 답변을 생성하지 못 했습니다."
            )
            route = final_state.get("route", "error")
            await message.channel.send(text_answer)

            # Send media buttons only when on RAG route
            if route == "rag":
                retrieved_docs = final_state.get("context") or []
                relevant_media_paths = []
                for doc in retrieved_docs:
                    doc_type = doc.metadata.get("type")
                    file_path = doc.metadata.get("path")
                    if (
                        doc_type in ["image", "table"]
                        and file_path
                        and os.path.exists(file_path)
                    ):
                        if file_path not in relevant_media_paths:
                            relevant_media_paths.append(file_path)

                if relevant_media_paths:
                    # 'MediaRequestVeiw' -> 'MediaRequestView' 오타 수정 (discord_views.py)
                    # 파일 이름을 기반으로 수정 제안:
                    # from src.wante_dash.ui.discord_views import MediaRequestView
                    media_view = MediaRequestView(file_paths=relevant_media_paths)
                    await message.channel.send(
                        "답변과 관련된 표 자료를 찾았습니다. 보시겠습니까?",
                        view=media_view,
                    )

            # Save log
            log_id = log_chat(
                user_name=str(message.author),
                is_dm=is_dm,
                question=question,
                answer=text_answer,
                retrieved_docs=final_state.get("context") or [],
                route=route,
            )

            # Send satisfaction button
            if route in ["rag", "counseling"] and log_id is not None:
                satisfaction_view = SatisfactionView(log_id=log_id)
                await message.channel.send(
                    "방금 답변이 유용하셨나요?", view=satisfaction_view
                )

        except Exception as e:
            # --- [핵심 수정] ---
            # '죄송합니다' 메시지를 보내는 라인을 삭제합니다.
            # 이제 오류는 터미널 로그에만 기록됩니다.
            print(f"[Error] Error executing LangGraph: {e}")

            # [삭제됨]
            # await message.channel.send(
            #     "죄송합니다. 답변을 처리하는 중 오류가 발생했습니다."
            # )


# Run the bot
if __name__ == "__main__":
    client = WanteDashBot(intents=intents)
    client.run(config.DISCORD_TOKEN)
