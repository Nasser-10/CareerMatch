"""Text preprocessing utilities for CareerMatch resume classification."""
from __future__ import annotations

import html
import re


def clean_resume(text: str) -> str:
    """Apply the same cleaning steps used in notebook 05."""
    text = html.unescape(str(text or "")).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def technical_tokenizer(text: str) -> list[str]:
    """Keep technical tokens such as C++, C#, .NET and Node.js intact."""
    return re.findall(
        r"c\+\+|c#|\.net|node\.js|[a-z][a-z0-9_+#]*(?:[.-][a-z0-9_+#]+)*",
        text.lower(),
    )
