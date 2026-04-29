import httpx
from openai import AsyncOpenAI, OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from backend.config import settings


# Synchronous client (used during ingestion/extraction)
_sync_client: OpenAI | None = None

# Async client (used during query serving)
_async_client: AsyncOpenAI | None = None


def get_sync_client() -> OpenAI:
    global _sync_client
    if _sync_client is None:
        _sync_client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=httpx.Timeout(settings.llm_timeout, connect=10.0),
        )
    return _sync_client


def get_async_client() -> AsyncOpenAI:
    global _async_client
    if _async_client is None:
        _async_client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=httpx.Timeout(settings.llm_timeout, connect=10.0),
        )
    return _async_client


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def chat_sync(
    messages: list[dict],
    temperature: float | None = None,
    max_tokens: int | None = None,
    response_format: dict | None = None,
) -> str:
    """Blocking chat completion — use during document ingestion."""
    kwargs = dict(
        model=settings.llm_model_name,
        messages=messages,
        temperature=temperature or settings.llm_temperature,
        max_tokens=max_tokens or settings.llm_max_tokens,
    )
    if response_format:
        kwargs["response_format"] = response_format

    response = get_sync_client().chat.completions.create(**kwargs)
    return response.choices[0].message.content


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
async def chat_async(
    messages: list[dict],
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """Async chat completion — use during query serving."""
    response = await get_async_client().chat.completions.create(
        model=settings.llm_model_name,
        messages=messages,
        temperature=temperature or settings.llm_temperature,
        max_tokens=max_tokens or settings.llm_max_tokens,
    )
    return response.choices[0].message.content


async def chat_stream(
    messages: list[dict],
    temperature: float | None = None,
    max_tokens: int | None = None,
):
    """Async streaming chat — yields text chunks."""
    stream = await get_async_client().chat.completions.create(
        model=settings.llm_model_name,
        messages=messages,
        temperature=temperature or settings.llm_temperature,
        max_tokens=max_tokens or settings.llm_max_tokens,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta
