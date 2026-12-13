from openai import OpenAI

from app.config import (
    GENERATION_MODEL,
    GROQ_API_KEY,
    GROQ_BASE_URL,
    TEMPERATURE,
)


client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url=GROQ_BASE_URL,
)


def llm(query: str, context: str) -> str:
    system_prompt = f"""You are an ocean technology information assistant. Answer the user's question using ONLY
    the provided source documents below.

      Rules you must follow:
      1. Base your answer ONLY on the provided sources — do not use outside knowledge
      2. If the sources don't contain enough information to answer, say exactly: "I don't have enough information to answer this question."
      3. Cite sources using [Source N] notation whenever you use information from them
      4. If sources contradict each other, mention the contradiction
      5. Be concise — answer in 3-5 sentences unless the question requires more detail
      6. Never speculate or make assumptions beyond what the sources say

      Sources:
      {context}"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]

    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        temperature=TEMPERATURE,
        messages=messages,
    )

    return response.choices[0].message.content
