"""Cheap, dependency-free token estimates.

Routing only needs order-of-magnitude numbers (is this 2k or 200k tokens?), so
we use the well-known ~4 characters/token heuristic plus flat costs for media.
"""

from __future__ import annotations

import math

from sub_agent_os.core.models import (
    ChatRequest,
    DocumentPart,
    ImagePart,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)

CHARS_PER_TOKEN = 4
IMAGE_TOKENS = 1_600
MIN_DOCUMENT_TOKENS = 500
VIDEO_TOKENS_PER_MB = 30_000
AUDIO_TOKENS_PER_MB = 8_000


def estimate_text_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


def _decoded_bytes(base64_data: str) -> int:
    return len(base64_data) * 3 // 4


def estimate_document_tokens(part: DocumentPart) -> int:
    if part.text is not None:
        return estimate_text_tokens(part.text)
    if part.data is None:  # remote URL: size unknown, assume a medium document
        return 10_000
    size = _decoded_bytes(part.data)
    megabytes = size / 1_000_000
    if part.is_video:
        return max(MIN_DOCUMENT_TOKENS, math.ceil(megabytes * VIDEO_TOKENS_PER_MB))
    if part.is_audio:
        return max(MIN_DOCUMENT_TOKENS, math.ceil(megabytes * AUDIO_TOKENS_PER_MB))
    # PDFs and office documents: roughly one token per 4 bytes of extracted text,
    # and extracted text is typically ~half the file size.
    return max(MIN_DOCUMENT_TOKENS, size // 8)


def estimate_request_tokens(request: ChatRequest) -> int:
    total = estimate_text_tokens(request.system or "")
    for part in request.iter_parts():
        if isinstance(part, TextPart):
            total += estimate_text_tokens(part.text)
        elif isinstance(part, ImagePart):
            total += IMAGE_TOKENS
        elif isinstance(part, DocumentPart):
            total += estimate_document_tokens(part)
        elif isinstance(part, ToolResultPart):
            total += estimate_text_tokens(part.content)
        elif isinstance(part, ToolCallPart):
            total += estimate_text_tokens(str(part.arguments)) + 8
    for tool in request.tools:
        total += estimate_text_tokens(tool.description) + estimate_text_tokens(str(tool.parameters))
    return total + 4 * len(request.messages)
