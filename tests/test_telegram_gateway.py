import pytest
from pydantic import ValidationError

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


def test_rejects_bool_allowed_user_id():
    with pytest.raises(ValueError):
        TelegramGateway(allowed_user_ids=[True])


@pytest.mark.parametrize("allowed_user_ids", [[], [123, 456]])
def test_rejects_non_single_operator_whitelist(allowed_user_ids):
    with pytest.raises(ValueError, match="exactly one"):
        TelegramGateway(allowed_user_ids=allowed_user_ids)


def test_normalized_update_rejects_coerced_telegram_user_id():
    with pytest.raises(ValidationError):
        NormalizedUpdate(
            update_id=1,
            telegram_user_id="123",
            chat_id=1,
            message_id=1,
            message_type="text",
            text="hi",
        )


def test_attachment_path_is_under_data_dir(tmp_path):
    path = attachment_path(tmp_path, file_unique_id="abc", extension=".jpg")

    assert path.parent == tmp_path / "attachments" / "telegram"
    assert path.name == "abc.jpg"


def test_attachment_path_normalizes_extension_and_creates_parent(tmp_path):
    path = attachment_path(tmp_path, file_unique_id="abc", extension="jpg")

    assert path == tmp_path / "attachments" / "telegram" / "abc.jpg"
    assert path.parent.is_dir()


def test_attachment_path_resolved_path_stays_under_root(tmp_path):
    path = attachment_path(tmp_path, file_unique_id="abc_123-XYZ", extension="jpg")
    root = (tmp_path / "attachments" / "telegram").resolve()

    assert path.resolve().is_relative_to(root)


@pytest.mark.parametrize(
    "file_unique_id",
    [
        "../escape",
        "..\\escape",
        "subdir/name",
        "/absolute",
        "C:\\absolute",
        "",
    ],
)
def test_attachment_path_rejects_unsafe_file_unique_id(tmp_path, file_unique_id):
    with pytest.raises(ValueError):
        attachment_path(tmp_path, file_unique_id=file_unique_id, extension=".jpg")


@pytest.mark.parametrize(
    "extension",
    [
        ".jpg/../../escape",
        "..\\..\\escape",
        "/jpg",
        "C:\\jpg",
        "",
    ],
)
def test_attachment_path_rejects_unsafe_extension(tmp_path, extension):
    with pytest.raises(ValueError):
        attachment_path(tmp_path, file_unique_id="abc", extension=extension)
