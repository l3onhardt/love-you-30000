from pydantic import BaseModel


class NormalizedUpdate(BaseModel):
    update_id: int
    telegram_user_id: int
    chat_id: int
    message_id: int
    message_type: str
    text: str | None = None
    caption: str | None = None
    file_id: str | None = None
    file_unique_id: str | None = None
