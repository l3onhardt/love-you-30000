from date_agent.agent.intent import IntentRouter


def test_routes_new_target_command():
    router = IntentRouter()

    intent = router.route("/new target-a")

    assert intent.name == "target_create"
    assert intent.args["alias"] == "target-a"


def test_routes_use_target_command():
    router = IntentRouter()

    intent = router.route("/use target-a")

    assert intent.name == "target_switch"
    assert intent.args["alias"] == "target-a"


def test_routes_feedback_natural_language():
    router = IntentRouter()

    intent = router.route("我发了自然版，她回哈哈哈")

    assert intent.name == "feedback"


def test_routes_targets_command():
    router = IntentRouter()

    intent = router.route("/targets")

    assert intent.name == "target_list"


def test_routes_user_profile_query_command():
    router = IntentRouter()

    intent = router.route("/me")

    assert intent.name == "user_profile_query"


def test_routes_target_profile_query_command():
    router = IntentRouter()

    intent = router.route("/profile")

    assert intent.name == "target_profile_query"


def test_routes_undo_command():
    router = IntentRouter()

    intent = router.route("/undo")

    assert intent.name == "undo"


def test_routes_start_command():
    router = IntentRouter()

    intent = router.route("/start")

    assert intent.name == "onboarding"


def test_routes_unknown_text_as_evidence_ingest():
    router = IntentRouter()

    intent = router.route("今天她说最近工作很忙")

    assert intent.name == "evidence_ingest"


def test_routes_date_review_natural_language():
    router = IntentRouter()

    intent = router.route("帮我复盘今天见面")

    assert intent.name == "date_review"


def test_routes_chat_advice_natural_language():
    router = IntentRouter()

    intent = router.route("她说下次再约，我怎么回")

    assert intent.name == "chat_advice"


def test_newbie_command_is_not_new_target():
    router = IntentRouter()

    intent = router.route("/newbie")

    assert intent.name == "evidence_ingest"
