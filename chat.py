from rag.chain import build_rag_chain

def main():
    chain = build_rag_chain()          # once
    print("MediAssist (type 'quit' to exit)")
    while True:
        q = input("You: ").strip()
        if not q:
            continue                   # empty → ask again
        if q.lower() in {"quit", "exit"}:
            print("Bye!")
            break
        print("MediAssist:", chain.invoke(q), "\n")

if __name__ == "__main__":
    main()