import config
from huggingface_hub import InferenceClient

MODELS = getattr(
    config,
    "HF_MODELS",
    ["meta-llama/Llama-3.1-8B-Instruct"],
)


def generate_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
    key = getattr(config, "HF_API_KEY", None)

    if not key:
        raise ValueError("HF_API_KEY missing in config.py")

    last_err = None

    for model in MODELS:
        try:
            client = InferenceClient(
                model=model,
                token=key
            )

            response = client.chat_completion(
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            last_err = e

    raise RuntimeError(
        f"Hugging Face Error\n"
        f"Models tried: {MODELS}\n"
        f"Last Error: {last_err}"
    )