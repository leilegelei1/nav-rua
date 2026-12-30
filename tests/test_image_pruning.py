from nav_robot_agent.cli import build_parser
from nav_robot_agent.provider.chat_bridge import encode_request, prune_history_images

PLACEHOLDER = {"type": "text", "text": "[earlier observation image omitted]"}


def _img(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _history():
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "step 0"},
                _img("https://example.com/0.png"),
                _img("https://example.com/0b.png"),
            ],
        },
        {
            "role": "assistant",
            "content": "moving",
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "obs 1"},
                _img("https://example.com/1.png"),
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Tool observation image(s):"},
                _img("https://example.com/2.png"),
                _img("https://example.com/3.png"),
            ],
        },
    ]


def test_prune_keeps_last_k_images_in_order_and_stubs_older():
    messages = _history()
    pruned = prune_history_images(messages, 3)
    kept_urls = []
    for message in pruned:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                kept_urls.append(part["image_url"]["url"])
    assert kept_urls == [
        "https://example.com/1.png",
        "https://example.com/2.png",
        "https://example.com/3.png",
    ]
    assert pruned[0]["content"] == [
        {"type": "text", "text": "step 0"},
        PLACEHOLDER,
        PLACEHOLDER,
    ]
    assert pruned[2]["content"] == [
        {"type": "text", "text": "obs 1"},
        _img("https://example.com/1.png"),
    ]
    assert pruned[3]["content"] == [
        {"type": "text", "text": "Tool observation image(s):"},
        _img("https://example.com/2.png"),
        _img("https://example.com/3.png"),
    ]


def test_prune_non_positive_limit_is_noop():
    messages = _history()
    assert prune_history_images(messages, 0) is messages
    assert prune_history_images(messages, -1) is messages


def test_prune_does_not_mutate_input_dicts():
    messages = _history()
    original_first_content = list(messages[0]["content"])
    original_third_content = list(messages[2]["content"])
    prune_history_images(messages, 2)
    assert messages[0]["content"] == original_first_content
    assert messages[2]["content"] == original_third_content
    assert messages[0]["content"][1] == _img("https://example.com/0.png")
    assert messages[2]["content"][1] == _img("https://example.com/1.png")


def test_encode_request_forwards_max_history_images():
    def user_image_item(i: int) -> dict:
        return {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": f"obs {i}"},
                {"type": "input_image", "image_url": f"https://example.com/{i}.png"},
            ],
        }

    request = {"model": "m", "input": [user_image_item(i) for i in range(4)]}

    body, _ = encode_request(request)
    images = [
        part
        for m in body["messages"]
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if part.get("type") == "image_url"
    ]
    assert len(images) == 4

    body, _ = encode_request(request, max_history_images=2)
    image_urls = []
    placeholders = 0
    for m in body["messages"]:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                image_urls.append(part["image_url"]["url"])
            elif part == PLACEHOLDER:
                placeholders += 1
    assert image_urls == [
        "https://example.com/2.png",
        "https://example.com/3.png",
    ]
    assert placeholders == 2


def test_cli_parses_max_history_images():
    args = build_parser().parse_args(
        ["agent-server", "--model", "m", "--max-history-images", "6"]
    )
    assert args.max_history_images == 6
