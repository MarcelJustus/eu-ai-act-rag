import sys

from src.retrieve import retrieve
from src.generate import generate


def query(question: str) -> str:
    chunks = retrieve(question)
    answer = generate(question, chunks)
    return answer


def main() -> None:
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        print("EU AI Act Compliance Assistant")
        print("Type your question and press Enter. Ctrl+C to exit.\n")
        question = input("Question: ").strip()
        if not question:
            print("No question provided.")
            sys.exit(1)

    print("\nSearching...\n")
    answer = query(question)
    print(answer)


if __name__ == "__main__":
    main()
