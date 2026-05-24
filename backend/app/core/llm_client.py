"""
LLM Client Factory.

Provides a unified interface to multiple LLM providers:
- Anthropic (Claude)
- OpenAI
- Google Gemini
- Groq

If the primary provider fails, automatically falls back to the configured fallback provider.
All providers return plain text strings for simplicity.
"""

import logging
from typing import Optional
from app.core.config import settings

logger = logging.getLogger(__name__)


async def call_anthropic(model: str, system: str, user_message: str, max_tokens: int = 1024) -> str:
    """Call Anthropic Claude API."""
    try:
        import anthropic
        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        response = await client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        logger.error(f"Anthropic call failed: {e}")
        raise


async def call_openai(model: str, system: str, user_message: str, max_tokens: int = 1024) -> str:
    """Call OpenAI API."""
    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        response = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"OpenAI call failed: {e}")
        raise


async def call_gemini(model: str, system: str, user_message: str, max_tokens: int = 1024) -> str:
    """Call Google Gemini API."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=settings.gemini_api_key)
        gemini_model = genai.GenerativeModel(
            model_name=model,
            system_instruction=system,
        )
        response = await gemini_model.generate_content_async(
            user_message,
            generation_config={"max_output_tokens": max_tokens},
        )
        return response.text
    except Exception as e:
        logger.error(f"Gemini call failed: {e}")
        raise


async def call_groq(model: str, system: str, user_message: str, max_tokens: int = 1024) -> str:
    """Call Groq API (OpenAI-compatible)."""
    try:
        from groq import AsyncGroq
        client = AsyncGroq(api_key=settings.groq_api_key)
        response = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"Groq call failed: {e}")
        raise


async def call_llm(
    provider: str,
    model: str,
    system: str,
    user_message: str,
    max_tokens: int = 1024,
    use_fallback: bool = True,
) -> str:
    """
    Unified LLM call with automatic fallback.

    Args:
        provider: 'anthropic', 'openai', 'gemini', or 'groq'
        model: Model name string for the chosen provider
        system: System prompt
        user_message: User message content
        max_tokens: Max tokens in response
        use_fallback: If True and primary fails, try the fallback provider

    Returns:
        Text response from the LLM

    Raises:
        RuntimeError if both primary and fallback fail
    """
    provider_map = {
        "anthropic": call_anthropic,
        "openai": call_openai,
        "gemini": call_gemini,
        "groq": call_groq,
    }

    call_fn = provider_map.get(provider)
    if not call_fn:
        raise ValueError(f"Unknown LLM provider: {provider}. Valid: {list(provider_map.keys())}")

    # --- Check API key is configured ---
    key_map = {
        "anthropic": settings.anthropic_api_key,
        "openai": settings.openai_api_key,
        "gemini": settings.gemini_api_key,
        "groq": settings.groq_api_key,
    }
    if not key_map.get(provider):
        logger.warning(f"No API key for provider '{provider}', trying fallback.")
        if use_fallback:
            return await _call_fallback(system, user_message, max_tokens)
        raise RuntimeError(f"No API key configured for provider: {provider}")

    # --- Primary call ---
    try:
        logger.debug(f"Calling LLM: provider={provider}, model={model}")
        result = await call_fn(model, system, user_message, max_tokens)
        return result
    except Exception as primary_error:
        logger.warning(f"Primary LLM call failed ({provider}/{model}): {primary_error}")

        if not use_fallback:
            raise

        # --- Fallback ---
        if provider == settings.fallback_provider:
            # Already on fallback provider, don't retry
            raise RuntimeError(
                f"Primary and fallback are the same provider ({provider}). "
                f"Original error: {primary_error}"
            )

        logger.info(
            f"Falling back to {settings.fallback_provider}/{settings.fallback_model}"
        )
        return await _call_fallback(system, user_message, max_tokens)


async def _call_fallback(system: str, user_message: str, max_tokens: int) -> str:
    """Internal helper to call the configured fallback provider."""
    fallback_fn = {
        "anthropic": call_anthropic,
        "openai": call_openai,
        "gemini": call_gemini,
        "groq": call_groq,
    }.get(settings.fallback_provider)

    if not fallback_fn:
        raise RuntimeError(f"Invalid fallback provider: {settings.fallback_provider}")

    fallback_key = {
        "anthropic": settings.anthropic_api_key,
        "openai": settings.openai_api_key,
        "gemini": settings.gemini_api_key,
        "groq": settings.groq_api_key,
    }.get(settings.fallback_provider)

    if not fallback_key:
        raise RuntimeError(
            f"Fallback provider '{settings.fallback_provider}' also has no API key configured. "
            "Please set at least one LLM API key in your .env file."
        )

    try:
        return await fallback_fn(settings.fallback_model, system, user_message, max_tokens)
    except Exception as fallback_error:
        raise RuntimeError(
            f"Both primary and fallback LLM calls failed. "
            f"Fallback error: {fallback_error}"
        )
