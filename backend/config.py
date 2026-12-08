import os

OPEN_MODEL = os.getenv("EASEMED_OPEN_MODEL") or "alibaba/qwen3.7-flash"
CLAUDE_MODEL = os.getenv("EASEMED_CLAUDE_MODEL") or "anthropic/claude-sonnet-4.6"
PDF_MODEL = os.getenv("EASEMED_PDF_MODEL") or "google/gemini-2.5-flash"
PDF_FALLBACK = os.getenv("EASEMED_PDF_FALLBACK") or "google/gemini-2.5-flash-lite"
