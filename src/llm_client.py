import os
from openai import OpenAI


class LLMClient:
    """
    Handles prompt construction and zero-temperature completion requests
    using the OpenAI API.
    """

    FALLBACK_RESPONSE = "I couldn't find this information in my knowledge base."

    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model_name = model_name

    @staticmethod
    def build_prompt(context_chunks: list[str], question: str) -> str:
        """
        Builds a strict context-bounded prompt instructing the LLM to rely
        solely on provided context and return exact fallback if missing.
        """
        context_str = "\n\n---\n\n".join(context_chunks)

        return f"""Context:
{context_str}

Question:
{question}

Instructions:

Answer ONLY using the context.

If answer cannot be found,
respond:

"{LLMClient.FALLBACK_RESPONSE}"
"""

    def query_llm(self, prompt: str) -> str:
        """
        Queries OpenAI GPT API with zero temperature for deterministic,
        context-bounded generation.
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set. Please set it in .env or environment.")

        client = OpenAI(api_key=api_key)

        response = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful Data Structures and Algorithms tutor. You answer strictly based on provided context."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.0
        )

        return response.choices[0].message.content.strip()

    def generate_answer(self, context_chunks: list[str], question: str) -> str:
        """
        Full LLM query lifecycle: checks context availability, builds prompt, and queries OpenAI.
        """
        if not context_chunks:
            return self.FALLBACK_RESPONSE

        prompt = self.build_prompt(context_chunks, question)
        return self.query_llm(prompt)
