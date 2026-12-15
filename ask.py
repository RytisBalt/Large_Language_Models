"""Answer one question with a configured RAG pipeline and print its sources."""
import argparse

from retrieve import CONDITIONS, Retriever, condition_settings


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Example: python ask.py --condition dense-rerank-k3 "Kada vyko Žalgirio mūšis?"',
    )
    parser.add_argument("question", help="Question to answer. Use quotes around the full question.")
    parser.add_argument(
        "--condition",
        choices=CONDITIONS,
        default="dense",
        help="RAG configuration (default: %(default)s).",
    )
    args = parser.parse_args()
    question = args.question.strip()
    if not question:
        parser.error("question must contain text.")

    from answer import ABSTAIN, Answerer

    settings = condition_settings(args.condition)
    hits = Retriever(args.condition).search(question, k=settings["k"])
    if not hits:
        print(ABSTAIN)
        return

    answerer = Answerer(settings["llm"])
    print(answerer.answer(question, hits)["answer"])

    print("\nRetrieved sources")
    for position, hit in enumerate(hits, start=1):
        print(f"[{position}] {hit['title']} ({hit['lang']}) "
              f"· {hit['chunk_id']} · score {hit['score']:.4f}")
        if hit.get("url"):
            print(f"    {hit['url']}")


if __name__ == "__main__":
    main()
