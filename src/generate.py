import os

from mistralai import Mistral
from dotenv import load_dotenv

from src.config import GENERATION_MODEL

load_dotenv()

SYSTEM_PROMPT = """You are a compliance assistant specialising in the EU AI Act (Regulation (EU) 2024/1689).

Answer questions strictly based on the retrieved context passages provided by the user.
Each passage is labelled with its Article and, where applicable, its Paragraph number.

Rules:
- Ground every claim in a specific passage. Do not draw on general knowledge.
- Cite sources inline using the format [Art. X] or [Art. X §Y] immediately after the relevant sentence.
- If the context does not contain enough information to answer, say so explicitly.
- Be precise and concise. Avoid unnecessary preamble.
- When listing obligations or requirements, use a numbered list."""


def build_user_message(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for chunk in chunks:
        art = chunk["article_number"]
        para = chunk["paragraph_number"]
        label = f"Art. {art}" if para == "0" else f"Art. {art} §{para}"
        context_blocks.append(f"[{label}]\n{chunk['text']}")

    context_str = "\n\n---\n\n".join(context_blocks)
    return f"Context:\n\n{context_str}\n\nQuestion: {question}"


def generate(question: str, chunks: list[dict]) -> str:
    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

    user_message = build_user_message(question, chunks)

    response = client.chat.complete(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    return response.choices[0].message.content
