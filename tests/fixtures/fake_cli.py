"""Stand-in for subscription CLIs (claude -p, gemini -p, ...). Behaviour comes from FAKE_CLI_MODE."""

import json
import os
import sys
import time

mode = os.environ.get("FAKE_CLI_MODE", "claude_ok")
prompt = sys.argv[-1] if os.environ.get("FAKE_CLI_ARG") == "1" else sys.stdin.read()

if mode == "claude_ok":
    print(
        json.dumps(
            {
                "type": "result",
                "is_error": False,
                "result": f"claude says: {prompt[-40:]}",
                "usage": {"input_tokens": 11, "output_tokens": 7},
            }
        )
    )
elif mode == "claude_limit":
    print(json.dumps({"type": "result", "is_error": True, "result": "Claude AI usage limit reached|1893456000"}))
    sys.exit(1)
elif mode == "claude_error_flag":
    print(json.dumps({"type": "result", "is_error": True, "result": "internal failure"}))
elif mode == "gemini_ok":
    print(json.dumps({"response": f"gemini says: {prompt[-40:]}", "stats": {}}))
elif mode == "gemini_quota":
    print(
        json.dumps({"error": {"message": "Quota exceeded for quota metric 'Gemini Pro Requests' (RESOURCE_EXHAUSTED)"}})
    )
elif mode == "text":
    print(f"plain reply to: {prompt.strip()[-40:]}")
elif mode == "tool_json":
    print('{"tool_call": {"name": "get_weather", "arguments": {"city": "Paris"}}}')
elif mode == "exit_error":
    print("boom: something broke", file=sys.stderr)
    sys.exit(3)
elif mode == "rate_limited":
    print("Error 429: Too Many Requests, slow down", file=sys.stderr)
    sys.exit(2)
elif mode == "sleep":
    time.sleep(30)
elif mode == "jsonl":
    print(json.dumps({"type": "thread.started"}))
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "first"}}))
    print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "final answer"}}))
elif mode == "not_json":
    print("this is not json")
