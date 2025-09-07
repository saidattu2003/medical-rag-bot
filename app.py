from rag_chain import create_rag_chain

def main():
    """
    Main function to run the Medical Q&A Bot.
    """
    # Create the RAG chain
    qa_chain = create_rag_chain()

    print("\n\n🩺 Medical Q&A Bot is ready. Ask your questions.")
    print("Type 'exit' or 'quit' to end the session.")

    while True:
        # Get user input
        query = input("\n> ")

        if query.lower() in ['exit', 'quit']:
            print("Exiting bot. Goodbye!")
            break

        # Process the query through the RAG chain
        print("Searching for an answer...")
        result = qa_chain({"query": query})

        # Display the result
        print("\n--- Answer ---")
        print(result["result"])

        # Display source citations
        print("\n--- Sources ---")
        sources = set([doc.metadata.get('source', 'Unknown') for doc in result["source_documents"]])
        for source in sources:
            print(f"- {source}")

if __name__ == "__main__":
    main()