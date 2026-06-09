from pathlib import Path

import pytest

from date_agent.telegram.attachments import attachment_path
from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.handlers import handle_attachment, handle_text


PROCESSING_FAILED_MESSAGE = "这条处理失败了，请稍后重试。"


class FakeUser:
    def __init__(self, user_id: int):
        self.id = user_id


class FakeChat:
    def __init__(self, chat_id: int = 456, chat_type: str = "private"):
        self.id = chat_id
        self.type = chat_type


class FakePhoto:
    def __init__(self, *, file_id: str, file_unique_id: str):
        self.file_id = file_id
        self.file_unique_id = file_unique_id


class FakeDocument:
    def __init__(self, *, file_id: str, file_unique_id: str, file_name: str):
        self.file_id = file_id
        self.file_unique_id = file_unique_id
        self.file_name = file_name


class FakeVideo:
    def __init__(
        self,
        *,
        file_id: str,
        file_unique_id: str,
        file_name: str | None = None,
        mime_type: str | None = None,
    ):
        self.file_id = file_id
        self.file_unique_id = file_unique_id
        self.file_name = file_name
        self.mime_type = mime_type


class FakeVoice:
    def __init__(
        self,
        *,
        file_id: str,
        file_unique_id: str,
        mime_type: str | None = None,
    ):
        self.file_id = file_id
        self.file_unique_id = file_unique_id
        self.mime_type = mime_type


class FakeAudio:
    def __init__(
        self,
        *,
        file_id: str,
        file_unique_id: str,
        file_name: str | None = None,
        mime_type: str | None = None,
    ):
        self.file_id = file_id
        self.file_unique_id = file_unique_id
        self.file_name = file_name
        self.mime_type = mime_type


class FakeTelegramFile:
    def __init__(self):
        self.downloaded_to: Path | None = None

    async def download_to_drive(self, custom_path) -> None:
        self.downloaded_to = Path(custom_path)
        self.downloaded_to.write_bytes(b"fake telegram bytes")


class FakeBot:
    def __init__(self, telegram_file: FakeTelegramFile):
        self.telegram_file = telegram_file
        self.file_ids: list[str] = []

    async def get_file(self, file_id: str):
        self.file_ids.append(file_id)
        return self.telegram_file


class FakeMessage:
    def __init__(
        self,
        text: str | None = None,
        message_id: int = 789,
        *,
        caption: str | None = None,
        photo: list[FakePhoto] | None = None,
        document: FakeDocument | None = None,
        video: FakeVideo | None = None,
        voice: FakeVoice | None = None,
        audio: FakeAudio | None = None,
    ):
        self.text = text
        self.message_id = message_id
        self.caption = caption
        self.photo = photo or []
        self.document = document
        self.video = video
        self.voice = voice
        self.audio = audio
        self.replies: list[str] = []

    async def reply_text(self, text: str) -> None:
        self.replies.append(text)


class FakeUpdate:
    def __init__(
        self,
        *,
        telegram_user_id: int = 123,
        text: str | None = "/start",
        update_id: int = 1,
        chat_type: str = "private",
        caption: str | None = None,
        photo: list[FakePhoto] | None = None,
        document: FakeDocument | None = None,
        video: FakeVideo | None = None,
        voice: FakeVoice | None = None,
        audio: FakeAudio | None = None,
    ):
        self.update_id = update_id
        self.effective_user = FakeUser(telegram_user_id)
        self.effective_chat = FakeChat(chat_type=chat_type)
        self.message = FakeMessage(
            text,
            caption=caption,
            photo=photo,
            document=document,
            video=video,
            voice=voice,
            audio=audio,
        )


class FakeApplication:
    def __init__(self, runtime, gateway, *, data_dir=None):
        self.bot_data = {"runtime": runtime, "gateway": gateway}
        if data_dir is not None:
            self.bot_data["data_dir"] = str(data_dir)


class FakeContext:
    def __init__(self, runtime, gateway, *, data_dir=None, bot=None):
        self.application = FakeApplication(runtime, gateway, data_dir=data_dir)
        self.bot = bot


class RecordingTelegramUpdateRepository:
    def __init__(self):
        self.started_update_ids: list[int] = []
        self.processed_update_ids: list[int] = []
        self.failed_updates: list[tuple[int, str]] = []
        self.update_statuses: dict[int, str] = {}

    def try_record_telegram_update(self, *, update_id: int, **_kwargs) -> bool:
        status = self.update_statuses.get(update_id)
        if status in {"processing", "processed"}:
            return False
        self.update_statuses[update_id] = "processing"
        self.started_update_ids.append(update_id)
        return True

    def mark_telegram_update_processed(self, update_id: int) -> None:
        self.update_statuses[update_id] = "processed"
        self.processed_update_ids.append(update_id)

    def mark_telegram_update_failed(self, update_id: int, error_message: str) -> None:
        self.update_statuses[update_id] = "failed"
        self.failed_updates.append((update_id, error_message))


class RecordingRuntime:
    def __init__(self, response: str = "runtime response"):
        self.response = response
        self.calls: list[tuple[int, str]] = []
        self.repo = RecordingTelegramUpdateRepository()

    def handle_text(self, *, telegram_user_id: int, text: str) -> str:
        self.calls.append((telegram_user_id, text))
        return self.response


class RecordingAttachmentRuntime:
    def __init__(self, response: str = "attachment response"):
        self.response = response
        self.calls: list[dict[str, object]] = []
        self.repo = RecordingTelegramUpdateRepository()

    def handle_attachment(self, **kwargs) -> str:
        self.calls.append(kwargs)
        return self.response


class RaisingRuntime:
    def __init__(self):
        self.calls: list[tuple[int, str]] = []
        self.repo = RecordingTelegramUpdateRepository()

    def handle_text(self, *, telegram_user_id: int, text: str) -> str:
        self.calls.append((telegram_user_id, text))
        raise RuntimeError("runtime failed")


class FailsOnceRuntime:
    def __init__(self, response: str = "retry succeeded"):
        self.response = response
        self.calls: list[tuple[int, str]] = []
        self.repo = RecordingTelegramUpdateRepository()

    def handle_text(self, *, telegram_user_id: int, text: str) -> str:
        self.calls.append((telegram_user_id, text))
        if len(self.calls) == 1:
            raise RuntimeError("runtime failed once")
        return self.response


@pytest.mark.asyncio
async def test_handle_text_authorizes_user_and_replies_with_runtime_response():
    runtime = RecordingRuntime("hello from runtime")
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = FakeUpdate(telegram_user_id=123, text="hi")
    context = FakeContext(runtime, gateway)

    await handle_text(update, context)

    assert runtime.calls == [(123, "hi")]
    assert update.message.replies == ["hello from runtime"]
    assert runtime.repo.processed_update_ids == [1]


@pytest.mark.asyncio
async def test_handle_text_sends_long_runtime_response_in_chunks():
    long_response = ("a" * 4000) + ("b" * 20)
    runtime = RecordingRuntime(long_response)
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = FakeUpdate(telegram_user_id=123, text="/status")
    context = FakeContext(runtime, gateway)

    await handle_text(update, context)

    assert update.message.replies == ["a" * 4000, "b" * 20]
    assert "".join(update.message.replies) == long_response
    assert all(len(reply) <= 4000 for reply in update.message.replies)


@pytest.mark.asyncio
async def test_handle_text_skips_duplicate_telegram_update_without_runtime_call():
    runtime = RecordingRuntime("hello from runtime")
    gateway = TelegramGateway(allowed_user_ids=[123])
    first_update = FakeUpdate(telegram_user_id=123, text="hi", update_id=44)
    duplicate_update = FakeUpdate(telegram_user_id=123, text="hi", update_id=44)
    context = FakeContext(runtime, gateway)

    await handle_text(first_update, context)
    await handle_text(duplicate_update, context)

    assert runtime.calls == [(123, "hi")]
    assert first_update.message.replies == ["hello from runtime"]
    assert duplicate_update.message.replies == []
    assert runtime.repo.started_update_ids == [44]
    assert runtime.repo.processed_update_ids == [44]


@pytest.mark.asyncio
async def test_handle_text_rejects_unauthorized_user_without_runtime_call():
    runtime = RecordingRuntime()
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = FakeUpdate(telegram_user_id=999, text="hi")
    context = FakeContext(runtime, gateway)

    await handle_text(update, context)

    assert runtime.calls == []
    assert update.message.replies == []


@pytest.mark.asyncio
async def test_handle_text_ignores_non_private_chat_without_runtime_call():
    runtime = RecordingRuntime()
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = FakeUpdate(telegram_user_id=123, text="hi", chat_type="group")
    context = FakeContext(runtime, gateway)

    await handle_text(update, context)

    assert runtime.calls == []
    assert update.message.replies == []


@pytest.mark.asyncio
async def test_handle_text_runtime_failure_replies_with_fixed_message():
    runtime = RaisingRuntime()
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = FakeUpdate(telegram_user_id=123, text="hi")
    context = FakeContext(runtime, gateway)

    await handle_text(update, context)

    assert runtime.calls == [(123, "hi")]
    assert update.message.replies == [PROCESSING_FAILED_MESSAGE]
    assert runtime.repo.failed_updates == [(1, "runtime failed")]


@pytest.mark.asyncio
async def test_handle_text_retries_failed_telegram_update():
    runtime = FailsOnceRuntime("retry worked")
    gateway = TelegramGateway(allowed_user_ids=[123])
    failed_update = FakeUpdate(telegram_user_id=123, text="hi", update_id=66)
    retry_update = FakeUpdate(telegram_user_id=123, text="hi", update_id=66)
    context = FakeContext(runtime, gateway)

    await handle_text(failed_update, context)
    await handle_text(retry_update, context)

    assert runtime.calls == [(123, "hi"), (123, "hi")]
    assert failed_update.message.replies == [PROCESSING_FAILED_MESSAGE]
    assert retry_update.message.replies == ["retry worked"]
    assert runtime.repo.started_update_ids == [66, 66]
    assert runtime.repo.failed_updates == [(66, "runtime failed once")]
    assert runtime.repo.processed_update_ids == [66]


@pytest.mark.asyncio
async def test_handle_attachment_downloads_photo_and_calls_runtime(tmp_path):
    runtime = RecordingAttachmentRuntime("saved")
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    largest_photo = FakePhoto(file_id="big-file", file_unique_id="bigUnique")
    update = FakeUpdate(
        telegram_user_id=123,
        text=None,
        photo=[
            FakePhoto(file_id="small-file", file_unique_id="smallUnique"),
            largest_photo,
        ],
        caption="Chat screenshot.",
    )
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(update, context)

    expected_path = attachment_path(
        tmp_path,
        file_unique_id=largest_photo.file_unique_id,
        extension=".jpg",
    )
    assert bot.file_ids == ["big-file"]
    assert telegram_file.downloaded_to == expected_path
    assert expected_path.read_bytes() == b"fake telegram bytes"
    assert runtime.calls == [
        {
            "telegram_user_id": 123,
            "message_type": "telegram_photo",
            "attachment_path": str(expected_path),
            "caption": "Chat screenshot.",
        }
    ]
    assert update.message.replies == ["saved"]


@pytest.mark.asyncio
async def test_handle_attachment_sends_long_runtime_response_in_chunks(tmp_path):
    long_response = ("甲" * 4000) + ("乙" * 30)
    runtime = RecordingAttachmentRuntime(long_response)
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    photo = FakePhoto(file_id="big-file", file_unique_id="bigUnique")
    update = FakeUpdate(
        telegram_user_id=123,
        text=None,
        photo=[photo],
        caption="Chat screenshot.",
    )
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(update, context)

    assert update.message.replies == ["甲" * 4000, "乙" * 30]
    assert "".join(update.message.replies) == long_response
    assert all(len(reply) <= 4000 for reply in update.message.replies)


@pytest.mark.asyncio
async def test_handle_attachment_skips_duplicate_telegram_update_without_download(
    tmp_path,
):
    runtime = RecordingAttachmentRuntime("saved")
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    photo = FakePhoto(file_id="big-file", file_unique_id="bigUnique")
    first_update = FakeUpdate(
        telegram_user_id=123,
        text=None,
        update_id=55,
        photo=[photo],
        caption="Chat screenshot.",
    )
    duplicate_update = FakeUpdate(
        telegram_user_id=123,
        text=None,
        update_id=55,
        photo=[photo],
        caption="Chat screenshot.",
    )
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(first_update, context)
    await handle_attachment(duplicate_update, context)

    assert bot.file_ids == ["big-file"]
    assert len(runtime.calls) == 1
    assert first_update.message.replies == ["saved"]
    assert duplicate_update.message.replies == []
    assert runtime.repo.started_update_ids == [55]
    assert runtime.repo.processed_update_ids == [55]


@pytest.mark.asyncio
async def test_handle_attachment_downloads_document_with_safe_extension(tmp_path):
    runtime = RecordingAttachmentRuntime("saved")
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    document = FakeDocument(
        file_id="doc-file",
        file_unique_id="docUnique",
        file_name="profile.png",
    )
    update = FakeUpdate(
        telegram_user_id=123,
        text=None,
        document=document,
        caption="Profile screenshot.",
    )
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(update, context)

    expected_path = attachment_path(
        tmp_path,
        file_unique_id=document.file_unique_id,
        extension=".png",
    )
    assert telegram_file.downloaded_to == expected_path
    assert runtime.calls[0]["message_type"] == "telegram_document"
    assert runtime.calls[0]["attachment_path"] == str(expected_path)
    assert update.message.replies == ["saved"]


@pytest.mark.asyncio
async def test_handle_attachment_downloads_video_and_calls_runtime(tmp_path):
    runtime = RecordingAttachmentRuntime("saved")
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    video = FakeVideo(
        file_id="video-file",
        file_unique_id="videoUnique",
        file_name="douyin-clip.mp4",
        mime_type="video/mp4",
    )
    update = FakeUpdate(
        telegram_user_id=123,
        text=None,
        video=video,
        caption="Her Douyin video.",
    )
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(update, context)

    expected_path = attachment_path(
        tmp_path,
        file_unique_id=video.file_unique_id,
        extension=".mp4",
    )
    assert bot.file_ids == ["video-file"]
    assert telegram_file.downloaded_to == expected_path
    assert runtime.calls == [
        {
            "telegram_user_id": 123,
            "message_type": "telegram_video",
            "attachment_path": str(expected_path),
            "caption": "Her Douyin video.",
        }
    ]
    assert update.message.replies == ["saved"]


@pytest.mark.asyncio
async def test_handle_attachment_downloads_voice_and_calls_runtime(tmp_path):
    runtime = RecordingAttachmentRuntime("saved")
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    voice = FakeVoice(
        file_id="voice-file",
        file_unique_id="voiceUnique",
        mime_type="audio/ogg",
    )
    update = FakeUpdate(telegram_user_id=123, text=None, voice=voice)
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(update, context)

    expected_path = attachment_path(
        tmp_path,
        file_unique_id=voice.file_unique_id,
        extension=".ogg",
    )
    assert bot.file_ids == ["voice-file"]
    assert telegram_file.downloaded_to == expected_path
    assert runtime.calls == [
        {
            "telegram_user_id": 123,
            "message_type": "telegram_voice",
            "attachment_path": str(expected_path),
            "caption": None,
        }
    ]
    assert update.message.replies == ["saved"]


@pytest.mark.asyncio
async def test_handle_attachment_downloads_audio_with_safe_extension(tmp_path):
    runtime = RecordingAttachmentRuntime("saved")
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    audio = FakeAudio(
        file_id="audio-file",
        file_unique_id="audioUnique",
        file_name="target-note.m4a",
        mime_type="audio/mp4",
    )
    update = FakeUpdate(
        telegram_user_id=123,
        text=None,
        audio=audio,
        caption="Her voice note.",
    )
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(update, context)

    expected_path = attachment_path(
        tmp_path,
        file_unique_id=audio.file_unique_id,
        extension=".m4a",
    )
    assert bot.file_ids == ["audio-file"]
    assert telegram_file.downloaded_to == expected_path
    assert runtime.calls == [
        {
            "telegram_user_id": 123,
            "message_type": "telegram_audio",
            "attachment_path": str(expected_path),
            "caption": "Her voice note.",
        }
    ]
    assert update.message.replies == ["saved"]


@pytest.mark.asyncio
async def test_handle_attachment_rejects_unauthorized_user_without_download(tmp_path):
    runtime = RecordingAttachmentRuntime()
    gateway = TelegramGateway(allowed_user_ids=[123])
    telegram_file = FakeTelegramFile()
    bot = FakeBot(telegram_file)
    update = FakeUpdate(
        telegram_user_id=999,
        text=None,
        photo=[FakePhoto(file_id="big-file", file_unique_id="bigUnique")],
    )
    context = FakeContext(runtime, gateway, data_dir=tmp_path, bot=bot)

    await handle_attachment(update, context)

    assert bot.file_ids == []
    assert runtime.calls == []
    assert update.message.replies == []
