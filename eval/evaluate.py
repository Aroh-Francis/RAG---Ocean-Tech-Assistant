import json
from pathlib import Path

from app.generate import llm
from app.retrieve import retrieve


REFUSAL = (
    "I don't have enough information to answer "
    "this question."
)


def main() -> None:
    test_path = Path(__file__).with_name("test_set.json")
    test_set = json.loads(test_path.read_text())

    retrieval_hits = 0
    citation_hits = 0
    refusal_hits = 0

    for item in test_set:
        retrieved, context = retrieve(item["question"])
        answer = llm(item["question"], context)

        retrieved_text = " ".join(
            doc.page_content.lower()
            for doc, _ in retrieved
        )
        if any(
            term.lower() in retrieved_text
            for term in item["expected_terms"]
        ):
            retrieval_hits += 1

        if item["expected_terms"] and "[Source " in answer:
            citation_hits += 1
        if item["unanswerable"] and REFUSAL in answer:
            refusal_hits += 1

    total = len(test_set)
    answerable = sum(not item["unanswerable"] for item in test_set)
    unanswerable = sum(item["unanswerable"] for item in test_set)

    print(f"Retrieval hit rate: {retrieval_hits}/{total}")
    print(f"Citation compliance: {citation_hits}/{answerable}")
    print(f"Unanswerable refusal compliance: {refusal_hits}/{unanswerable}")


if __name__ == "__main__":
    main()
