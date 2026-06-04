from telegram import Update
from telegram.ext import ContextTypes

from date_agent.agent.runtime import AgentRuntime


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    runtime: AgentRuntime = context.application.bot_data["runtime"]
    if (
        update.effective_user is None
        or update.message is None
        or update.message.text is None
    ):
        return
    response = runtime.handle_text(
        telegram_user_id=update.effective_user.id,
        text=update.message.text,
    )
    await update.message.reply_text(response[:4000])
