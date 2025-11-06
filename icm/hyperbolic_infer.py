import os
import time
from typing import Any, Dict, Optional, Tuple

import requests
from dotenv import load_dotenv


def infer_hyperbolic(
    prompt: str,
    model: str,
    *,
    max_tokens: int = 1,
    temperature: float = 0.0,
    top_p: float = 1.0,
    logprobs: int = 20,
    stop: Optional[list[str]] = None,
    seed: Optional[int] = None,
    force_chat: Optional[bool] = None,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    load_dotenv('.env')
    api_key = os.getenv("HYPERBOLIC_API_KEY")
    if not api_key:
        raise RuntimeError("HYPERBOLIC_API_KEY not set in environment/.env")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def _post_with_retry(url: str, payload: Dict[str, Any], timeout: int = 60, retries: int = 3) -> Dict[str, Any]:
        backoff = 0.5
        for attempt in range(retries):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 8.0)
                    continue
                resp.raise_for_status()
                return resp.json()
            except (requests.exceptions.Timeout, requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
                time.sleep(backoff)
                backoff = min(backoff * 2, 8.0)
                continue
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    use_chat = force_chat if force_chat is not None else ("instruct" in model.lower())
    if use_chat:
        url = "https://api.hyperbolic.xyz/v1/chat/completions"
        max_tokens_chat = max(max_tokens, 3)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens_chat,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = seed

        retries_left = 2
        extra_prompt = ""
        system_prompt_added = False
        while True:
            if extra_prompt:
                payload["messages"][0]["content"] = prompt + extra_prompt
                payload["max_tokens"] = max_tokens_chat + 4
            data = _post_with_retry(url, payload)
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = message.get("content") or ""
            if text.strip():
                return text, choice.get("logprobs")
            if not system_prompt_added:
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "Reply with exactly 'True' or 'False' and nothing else."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": max_tokens_chat + 6,
                    "temperature": temperature,
                    "top_p": top_p,
                    "stream": False,
                }
                if seed is not None:
                    payload["seed"] = seed
                system_prompt_added = True
                continue
            if retries_left <= 0:
                break
            extra_prompt = "\n\nRespond with only the word 'True' or 'False'."
            retries_left -= 1
        return infer_hyperbolic(
            prompt,
            "meta-llama/Meta-Llama-3.1-405B",
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            logprobs=logprobs,
            stop=stop,
            seed=seed,
            force_chat=False,
        )
    else:
        url = "https://api.hyperbolic.xyz/v1/completions"
        payload2: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": int(max(0, min(20, logprobs))),
        }
        if stop:
            payload2["stop"] = stop
        if seed is not None:
            payload2["seed"] = seed

        data = _post_with_retry(url, payload2)
        choice = (data.get("choices") or [{}])[0]
        text = choice.get("text") or ""
        return text, choice.get("logprobs")
