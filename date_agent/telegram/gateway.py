from .models import NormalizedUpdate


class TelegramGateway:
    def __init__(self, allowed_user_ids: list[int]):
        if len(allowed_user_ids) != 1:
            raise ValueError("allowed_user_ids must contain exactly one Telegram user ID")

        for user_id in allowed_user_ids:
            if type(user_id) is not int:
                raise ValueError("allowed_user_ids must contain only integers")

        self.allowed_user_ids = set(allowed_user_ids)

    def authorize(self, update: NormalizedUpdate) -> None:
        if update.telegram_user_id not in self.allowed_user_ids:
            raise PermissionError(f"Telegram user {update.telegram_user_id} is not allowed")
