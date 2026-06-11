"""
LLM provider abstraction supporting OpenAI, Ollama, and HuggingFace.
"""

import os
from typing import Dict, Any, Optional

try:
    import openai
except ImportError:
    openai = None

try:
    import ollama
except ImportError:
    ollama = None

try:
    from transformers import pipeline
except ImportError:
    pipeline = None


class LLMProvider:
    def __init__(self, provider: str = 'openai', model_name: str = 'gpt-4.1-mini'):
        self.provider = provider
        self.model_name = model_name
        self.client = self._initialize_client()

    def _initialize_client(self):
        if self.provider == 'openai':
            if openai is None:
                raise ImportError('openai library is not installed')
            openai.api_key = os.getenv('OPENAI_API_KEY')
            return openai

        if self.provider == 'ollama':
            if ollama is None:
                raise ImportError('ollama library is not installed')
            return ollama

        if self.provider == 'hf':
            if pipeline is None:
                raise ImportError('transformers library is not installed')
            return pipeline('text-generation', model=self.model_name)

        raise ValueError(f'Unsupported provider: {self.provider}')

    def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.2) -> str:
        if self.provider == 'openai':
            response = self.client.ChatCompletion.create(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()

        if self.provider == 'ollama':
            result = self.client.chat(self.model_name, prompt)
            return result['response']

        if self.provider == 'hf':
            output = self.client(prompt, max_length=max_tokens, temperature=temperature)
            return output[0]['generated_text'].strip()

        raise ValueError(f'Unsupported provider: {self.provider}')
