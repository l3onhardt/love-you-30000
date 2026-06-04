import logging

from telegram import Update
from telegram.ext import ContextTypes

from date_agent.agent.runtime import AgentRuntime
from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.models import NormalizedUpdate


PROCESSING_FAILED_MESSAGE = "这条处理失败了，请稍后重试。"


logger = logging.getLogger(__name__)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    runtime: AgentRuntime = context.application.bot_data["runtime"]
    gateway: TelegramGateway = context.application.bot_data["gateway"]
    if (
        update.effective_user is None
        or update.effective_chat is None
        or update.message is None
        or update.message.text is None
    ):
        return

    if update.effective_chat.type != "private":
        return

    normalized_update = NormalizedUpdate(
        update_id=update.update_id,
        telegram_user_id=update.effective_user.id,
        chat_id=update.effective_chat.id,
        message_id=update.message.message_id,
        message_type="text",
        text=update.message.text,
    )
    try:
        gateway.authorize(normalized_update)
    except PermissionError:
        return

    try:
        response = runtime.handle_text(
            telegram_user_id=update.effective_user.id,
            text=update.message.text,
        )
    except Exception:
        logger.exception("Failed to handle Telegram text update")
        await update.message.reply_text(PROCESSING_FAILED_MESSAGE)
        return

    await update.message.reply_text(response[:4000])
