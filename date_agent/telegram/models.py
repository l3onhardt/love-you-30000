from pydantic import BaseModel, StrictInt


class NormalizedUpdate(BaseModel):
    update_id: StrictInt
    telegram_user_id: StrictInt
    chat_id: StrictInt
    message_id: StrictInt
    message_type: str
    text: str | None = None
    caption: str | None = None
    file_id: str | None = None
    file_unique_id: str | None = None
