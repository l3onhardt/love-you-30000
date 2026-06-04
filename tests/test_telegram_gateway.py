import pytest

from date_agent.telegram.attachments import attachment_path
from date_agent.telegram.gateway import TelegramGateway
from date_agent.telegram.models import NormalizedUpdate


def test_rejects_non_whitelisted_user():
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = NormalizedUpdate(
        update_id=1,
        telegram_user_id=999,
        chat_id=1,
        message_id=1,
        message_type="text",
        text="hi",
    )

    with pytest.raises(PermissionError):
        gateway.authorize(update)


def test_accepts_whitelisted_private_text():
    gateway = TelegramGateway(allowed_user_ids=[123])
    update = NormalizedUpdate(
        update_id=1,
        telegram_user_id=123,
        chat_id=1,
        message_id=1,
        message_type="text",
        text="hi",
    )

    assert gateway.authorize(update) is None


def test_attachment_path_is_under_data_dir(tmp_path):
    path = attachment_path(tmp_path, file_unique_id="abc", extension=".jpg")

    assert path.parent == tmp_path / "attachments" / "telegram"
    assert path.name == "abc.jpg"


def test_attachment_path_normalizes_extension_and_creates_parent(tmp_path):
    path = attachment_path(tmp_path, file_unique_id="abc", extension="jpg")

    assert path == tmp_path / "attachments" / "telegram" / "abc.jpg"
    assert path.parent.is_dir()
