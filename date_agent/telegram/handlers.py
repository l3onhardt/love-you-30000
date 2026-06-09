import logging
from pathlib import Path

from telegram import Update
from telegram.ext import ContextTypes

from date_agent.agent.runtime import AgentRuntime
from date_agent.telegram.attachments import attachment_path
from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.models import NormalizedUpdate


PROCESSING_FAILED_MESSAGE = "这条处理失败了，请稍后重试。"
TELEGRAM_REPLY_CHUNK_SIZE = 4000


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

    recorded_update = False
    try:
        recorded_update = _try_record_telegram_update(runtime, normalized_update)
        if not recorded_update:
            return
        response = runtime.handle_text(
            telegram_user_id=update.effective_user.id,
            text=update.message.text,
        )
    except Exception as exc:
        if recorded_update:
            _mark_telegram_update_failed(runtime, update.update_id, exc)
        logger.exception("Failed to handle Telegram text update")
        await update.message.reply_text(PROCESSING_FAILED_MESSAGE)
        return

    _mark_telegram_update_processed(runtime, update.update_id)
    await _reply_text_chunks(update.message, response)


async def handle_attachment(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    runtime: AgentRuntime = context.application.bot_data["runtime"]
    gateway: TelegramGateway = context.application.bot_data["gateway"]
    if (
        update.effective_user is None
        or update.effective_chat is None
        or update.message is None
    ):
        return

    if update.effective_chat.type != "private":
        return

    attachment = _attachment_from_message(update.message)
    if attachment is None:
        return

    normalized_update = NormalizedUpdate(
        update_id=update.update_id,
        telegram_user_id=update.effective_user.id,
        chat_id=update.effective_chat.id,
        message_id=update.message.message_id,
        message_type=attachment["message_type"],
        caption=update.message.caption,
        file_id=attachment["file_id"],
        file_unique_id=attachment["file_unique_id"],
    )
    try:
        gateway.authorize(normalized_update)
    except PermissionError:
        return

    recorded_update = False
    try:
        recorded_update = _try_record_telegram_update(runtime, normalized_update)
        if not recorded_update:
            return
        data_dir = context.application.bot_data["data_dir"]
        local_path = attachment_path(
            data_dir,
            file_unique_id=attachment["file_unique_id"],
            extension=attachment["extension"],
        )
        telegram_file = await context.bot.get_file(attachment["file_id"])
        await telegram_file.download_to_drive(custom_path=local_path)
        response = runtime.handle_attachment(
            telegram_user_id=update.effective_user.id,
            message_type=attachment["message_type"],
            attachment_path=str(local_path),
            caption=update.message.caption,
        )
    except Exception as exc:
        if recorded_update:
            _mark_telegram_update_failed(runtime, update.update_id, exc)
        logger.exception("Failed to handle Telegram attachment update")
        await update.message.reply_text(PROCESSING_FAILED_MESSAGE)
        return

    _mark_telegram_update_processed(runtime, update.update_id)
    await _reply_text_chunks(update.message, response)


async def _reply_text_chunks(message, text: str) -> None:
    for start in range(0, len(text), TELEGRAM_REPLY_CHUNK_SIZE):
        await message.reply_text(text[start : start + TELEGRAM_REPLY_CHUNK_SIZE])


def _try_record_telegram_update(
    runtime: AgentRuntime,
    update: NormalizedUpdate,
) -> bool:
    repo = getattr(runtime, "repo", None)
    if repo is None:
        return True
    return repo.try_record_telegram_update(
        update_id=update.update_id,
        telegram_user_id=update.telegram_user_id,
        chat_id=update.chat_id,
        message_id=update.message_id,
        message_type=update.message_type,
        raw_update=update.model_dump(mode="json", exclude_none=True),
    )


def _mark_telegram_update_processed(
    runtime: AgentRuntime,
    update_id: int,
) -> None:
    repo = getattr(runtime, "repo", None)
    if repo is not None:
        repo.mark_telegram_update_processed(update_id)


def _mark_telegram_update_failed(
    runtime: AgentRuntime,
    update_id: int,
    exc: Exception,
) -> None:
    repo = getattr(runtime, "repo", None)
    if repo is not None:
        repo.mark_telegram_update_failed(update_id, str(exc))


def _attachment_from_message(message) -> dict[str, str] | None:
    photos = getattr(message, "photo", None) or []
    if photos:
        photo = photos[-1]
        return {
            "message_type": "telegram_photo",
            "file_id": photo.file_id,
            "file_unique_id": photo.file_unique_id,
            "extension": ".jpg",
        }

    video = getattr(message, "video", None)
    if video is not None:
        return {
            "message_type": "telegram_video",
            "file_id": video.file_id,
            "file_unique_id": video.file_unique_id,
            "extension": _video_extension(
                file_name=getattr(video, "file_name", None),
                mime_type=getattr(video, "mime_type", None),
            ),
        }

    voice = getattr(message, "voice", None)
    if voice is not None:
        return {
            "message_type": "telegram_voice",
            "file_id": voice.file_id,
            "file_unique_id": voice.file_unique_id,
            "extension": _audio_extension(
                file_name=None,
                mime_type=getattr(voice, "mime_type", None),
                default=".ogg",
            ),
        }

    audio = getattr(message, "audio", None)
    if audio is not None:
        return {
            "message_type": "telegram_audio",
            "file_id": audio.file_id,
            "file_unique_id": audio.file_unique_id,
            "extension": _audio_extension(
                file_name=getattr(audio, "file_name", None),
                mime_type=getattr(audio, "mime_type", None),
                default=".mp3",
            ),
        }

    document = getattr(message, "document", None)
    if document is not None:
        return {
            "message_type": "telegram_document",
            "file_id": document.file_id,
            "file_unique_id": document.file_unique_id,
            "extension": _document_extension(getattr(document, "file_name", None)),
        }

    return None


def _document_extension(file_name: str | None) -> str:
    if not file_name:
        return ".bin"
    suffix = Path(file_name).suffix
    return suffix or ".bin"


def _video_extension(*, file_name: str | None, mime_type: str | None) -> str:
    if file_name:
        suffix = Path(file_name).suffix
        if suffix:
            return suffix
    if mime_type == "video/mp4":
        return ".mp4"
    return ".mp4"


def _audio_extension(
    *,
    file_name: str | None,
    mime_type: str | None,
    default: str,
) -> str:
    if file_name:
        suffix = Path(file_name).suffix
        if suffix:
            return suffix
    if mime_type == "audio/ogg":
        return ".ogg"
    if mime_type == "audio/mpeg":
        return ".mp3"
    if mime_type == "audio/mp4":
        return ".m4a"
    if mime_type == "audio/x-m4a":
        return ".m4a"
    if mime_type == "audio/wav":
        return ".wav"
    return default
