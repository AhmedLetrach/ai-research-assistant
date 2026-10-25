
from src.agent import ask_agent


def main():
    print("Research Assistant")
    print("Ask a research question, or type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.casefold() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            answer = ask_agent(question)
            print(f"\nAssistant: {answer}")

        except Exception as error:
            # Show a helpful message without crashing the application.
            print(f"\nSomething went wrong: {error}")


if __name__ == "__main__":
    main()
