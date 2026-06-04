from .models import NormalizedUpdate


class TelegramGateway:
    def __init__(self, allowed_user_ids: list[int]):
        self.allowed_user_ids = set(allowed_user_ids)

    def authorize(self, update: NormalizedUpdate) -> None:
        if update.telegram_user_id not in self.allowed_user_ids:
            raise PermissionError(f"Telegram user {update.telegram_user_id} is not allowed")
