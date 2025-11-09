### src/wante_dash/ui/discord_views.py
# 기존 discord_bot.py의 View 클래스
import discord
import os
import discord.ui

# 내부 모듈 임포트
from src.wante_dash.core.database import update_satisfaction


class MediaRequestView(discord.ui.View):
    def __init__(self, file_paths: list[str]):
        super().__init__(timeout=180)
        self.file_paths = file_paths

    @discord.ui.button(label="관련 표/이미지 보기", style=discord.ButtonStyle.primary)
    async def send_media_button(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ):
        await interaction.response.defer(ephemeral=True, thinking=True)
        file_list = []
        for file_path in self.file_paths:
            if os.path.exists(file_path):
                file_list.append(discord.File(file_path))
            else:
                print(f"[View 오류] 파일을 찾을 수 없음: {file_path}")

        if file_list:
            await interaction.followup.send(
                "요청하신 관련 자료입니다.:", files=file_list, ephemeral=True
            )
        else:
            await interaction.followup.send(
                "죄송합니다. 요청하신 파일을 처리하는 중 오류가 발생합니다.",
                ephemeral=True,
            )

        button.disabled = True
        button.label = "자료 전송 완료"
        await interaction.message.edit(view=self)


class SatisfactionView(discord.ui.View):
    def __init__(self, log_id: int):
        super().__init__(timeout=300)
        self.log_id = log_id

    @discord.ui.button(label="유용했어요", style=discord.ButtonStyle.success)
    async def useful_button(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ):
        # DB 로직을 core.database로 위임
        update_satisfaction(self.log_id, 1)
        await interaction.response.send_message("피드백 감사합니다! ", ephemeral=True)

        for item in self.children:
            item.disabled = True
        await interaction.message.edit(content="피드백 감사합니다!", view=self)

    @discord.ui.button(label="개선이 필요해요", style=discord.ButtonStyle.danger)
    async def improve_button(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ):
        # DB 로직을 core.database로 위임
        update_satisfaction(self.log_id, -1)
        await interaction.response.send_message(
            "소중한 의견 감사합니다. 개선에 참고 하겠습니다.", ephemeral=True
        )

        for item in self.children:
            item.disabled = True
        await interaction.message.edit(content="피드백 감사합니다!", view=self)
