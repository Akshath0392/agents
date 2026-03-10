from config import LLM_PROVIDER, LLM_MODEL
from agent import run_agent


def main():
    print("Stock Market Agent (BSE + NSE)")
    print(f"LLM Provider: {LLM_PROVIDER} | Model: {LLM_MODEL}")
    print("Ask about any BSE or NSE listed stock. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        run_agent(user_input)


if __name__ == "__main__":
    main()
