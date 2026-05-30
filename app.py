import json
from src.document_processor import process_financial_report
from src.analyst_chain import build_analyst_system
from langchain_core.messages import HumanMessage, AIMessage

def main():
    """
    The main execution loop for the AI Financial Report Analyst application.

    This script orchestrates the entire application lifecycle:
    1. It triggers the document processor to ingest and vectorize a financial PDF.
    2. It initializes the two-stage Multi-Turn RAG pipeline.
    3. It manages a simulated interactive session by feeding sequential queries 
       and updating the persistent conversation history state.
    """
    print("=== Initializing AI Financial Report Analyst ===")

    # Path where your downloaded financial document resides.
    # This acts as the single source of truth for the RAG pipeline.
    target_pdf = "data/financial_report.pdf"

    try:
        # Step 1: Initialize the Vector Engine
        # Calls `process_financial_report` to parse the PDF, chunk it, generate embeddings,
        # and load them into a local FAISS index. Returns a retriever bound to this index.
        retriever = process_financial_report(target_pdf)

        # Step 2: Build the Conversational Pipeline
        # Calls `build_analyst_system` passing the populated FAISS retriever.
        # This returns the fully constructed LCEL chain (Contextualization -> Retrieval -> Generation).
        analyst_chain = build_analyst_system(retriever)

        # Step 3: Initialize Local State Storage
        # An empty array that will store the sequential log of the conversation.
        # It gets populated with LangChain message objects (HumanMessage, AIMessage).
        # This state is passed into the chain on every invocation to provide memory.
        chat_session_history = []

        # Simulated User Journey demonstrating deep multi-turn contextual tracking.
        # Notice how Turn 3 relies on the context established in Turns 1 and 2.
        simulated_queries = [
            "What are the main revenue drivers and growth metrics discussed in the report?",
            "What operational or market risks did leadership flag as threats?",
            "Can you synthesize both summaries we just discussed into a brief executive overview?"
        ]

        # Step 4: Execute the Conversational Loop
        for turn_idx, user_query in enumerate(simulated_queries, 1):
            print(f"\n[Turn {turn_idx}] Client Question: '{user_query}'")

            # Execute the conversational pipeline via `invoke`.
            # We pass a dictionary containing the raw query ('input') and the current state 
            # of the conversation ('chat_history').
            output_payload = analyst_chain.invoke({
                "input": user_query,
                "chat_history": chat_session_history
            })

            # The 'answer' key in the output payload contains the generated LLM text.
            ai_response = output_payload["answer"]
            print(f"\nAI Analyst Response:\n{ai_response}")
            print("-" * 60)

            # Commit the current exchange into the system memory cache.
            # This ensures that on the *next* loop iteration, the `analyst_chain` has 
            # access to the context of this current turn for coreference resolution.
            chat_session_history.extend([
                HumanMessage(content=user_query),
                AIMessage(content=ai_response)
            ])

    except Exception as error_context:
        print(f"\nExecution halted due to configuration failure: {error_context}")

if __name__ == "__main__":
    main()