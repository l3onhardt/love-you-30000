import pytest

from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.handlers import handle_text


PROCESSING_FAILED_MESSAGE = "这条处理失败了，请稍后重试。"


class FakeUser:
    def __init__(self, user_id: int):
        self.id = user_id


class FakeChat:
    def __init__(self, chat_id: int = 456, chat_type: str = "private"):
        self.id = chat_id
        self.type = chat_type


class FakeMessage:
    def __init__(self, text: str, message_id: int = 789):
        self.text = text
        self.message_id = message_id
        self.replies: list[str] = []

    async def reply_text(self, text: str) -> None:
        self.replies.append(text)


class FakeUpdate:
    def __init__(
        self,
        *,
        telegram_user_id: int = 123,
        text: str = "/start",
        update_id: int = 1,
        chat_type: str = "private",
    ):
        self.update_id = update_id
        self.effective_user = FakeUser(telegram_user_id)
        self.effective_chat = FakeChat(chat_type=chat_type)
        self.message = FakeMessage(text)


class FakeApplication:
    def __init__(self, runtime, gateway):
        self.bot_data = {"runtime": runtime, "gateway": gateway}


class FakeContext:
    def __init__(self, runtime, gateway):
        self.application = FakeApplication(runtime, gateway)


class RecordingRuntime:
    def __init__(self, response: str = "runtime response"):
        self.response = response
        self.calls: list[tuple[int, str]] = []

    def handle_text(self, *, telegram_user_id: int, text: str) -> str:
        self.calls.append((telegram_user_id, text))
        return self.response


class RaisingRuntime:
    def __init__(self):
        self.calls: list[tuple[int, str]] = []

    def handle_text(self, *, telegram_user_id: int, text: str) -> str:
        self.calls.append((telegram_user_id, text))
        raise RuntimeError("runtime failed")


@pytest.mark.asyncio
async def test_handle_text_authorizes_user_and_replies_with_runtime_response():
    runtime = RecordingRuntime("hello from runtime")
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = FakeUpdate(telegram_user_id=123, text="hi")
    context = FakeContext(runtime, gateway)

    await handle_text(update, context)

    assert runtime.calls == [(123, "hi")]
    assert update.message.replies == ["hello from runtime"]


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
