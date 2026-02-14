"""
OpenAI API wrapper with retry logic and token usage tracking.

Provides the core `gpt()` function used by all task methods for LLM calls.
Tracks cumulative token usage and cost across an experiment run.
"""

import os
import logging
from typing import Optional

import backoff
import openai

logger = logging.getLogger(__name__)

completion_tokens = 0
prompt_tokens = 0

client: Optional[openai.OpenAI] = None


def _get_client() -> openai.OpenAI:
    """Lazily initialize the OpenAI client."""
    global client
    if client is None:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it with: export OPENAI_API_KEY='your-key-here'"
            )
        base_url = os.getenv("OPENAI_API_BASE", None)
        client = openai.OpenAI(api_key=api_key, base_url=base_url)
    return client


@backoff.on_exception(backoff.expo, openai.RateLimitError, max_tries=8)
def completions_with_backoff(**kwargs) -> openai.types.chat.ChatCompletion:
    """Call the OpenAI ChatCompletion API with exponential backoff on rate limits."""
    return _get_client().chat.completions.create(**kwargs)


def gpt(
    prompt: str,
    model: str = "gpt-4o",
    temperature: float = 0.7,
    max_tokens: int = 1000,
    n: int = 1,
    stop: Optional[list[str]] = None,
) -> list[str]:
    """
    Send a prompt to the OpenAI API and return a list of completions.

    Args:
        prompt: The user message to send.
        model: OpenAI model identifier.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens per completion.
        n: Number of completions to generate.
        stop: Optional stop sequences.

    Returns:
        List of completion strings.
    """
    messages = [{"role": "user", "content": prompt}]
    return chatgpt(messages, model=model, temperature=temperature,
                   max_tokens=max_tokens, n=n, stop=stop)


def chatgpt(
    messages: list[dict],
    model: str = "gpt-4o",
    temperature: float = 0.7,
    max_tokens: int = 1000,
    n: int = 1,
    stop: Optional[list[str]] = None,
) -> list[str]:
    """
    Send messages to OpenAI ChatCompletion API, handling batching for large n.

    Args:
        messages: List of message dicts with 'role' and 'content'.
        model: OpenAI model identifier.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens per completion.
        n: Total number of completions to generate.
        stop: Optional stop sequences.

    Returns:
        List of completion strings.
    """
    global completion_tokens, prompt_tokens
    outputs = []
    remaining = n
    while remaining > 0:
        batch_size = min(remaining, 20)
        remaining -= batch_size
        res = completions_with_backoff(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            n=batch_size,
            stop=stop,
        )
        outputs.extend([choice.message.content for choice in res.choices])
        if res.usage:
            completion_tokens += res.usage.completion_tokens
            prompt_tokens += res.usage.prompt_tokens
    return outputs


def gpt_usage(backend: str = "gpt-4o") -> dict:
    """
    Calculate cumulative token usage and estimated cost.

    Args:
        backend: Model name for cost calculation.

    Returns:
        Dict with completion_tokens, prompt_tokens, and cost.
    """
    global completion_tokens, prompt_tokens
    cost_map = {
        "gpt-4": {"prompt": 0.03, "completion": 0.06},
        "gpt-3.5-turbo": {"prompt": 0.0015, "completion": 0.002},
        "gpt-4o": {"prompt": 0.0025, "completion": 0.01},
        "gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
    }
    rates = cost_map.get(backend, cost_map["gpt-4o"])
    cost = (
        completion_tokens / 1000 * rates["completion"]
        + prompt_tokens / 1000 * rates["prompt"]
    )
    return {
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "cost": cost,
    }
