# 3. Orchestration Pipeline (src/analyst_chain.py)
# This module ties your dynamic vector index, your dual-stage prompt templates, your conversation memory mapping, and your Hugging Face execution client together using LangChain's retrieval chain APIs.


import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from src.prompt_templates import context_aware_prompt, financial_analyst_prompt

# Load environment variables, specifically looking for HUGGINGFACEHUB_API_TOKEN
load_dotenv()

def build_analyst_system(retriever, model_id="meta-llama/Meta-Llama-3-8B-Instruct"):
    """
    Constructs a conversational retrieval QA pipeline with explicit history awareness.
    
    This function sets up the two-stage Multi-Turn RAG Pipeline:
    1. Contextualization: Condenses chat history and the new query into a standalone query.
    2. Retrieval & Synthesis: Fetches relevant documents based on the standalone query and 
       generates the final answer using the LLM.
       
    Args:
        retriever: The LangChain retriever object (backed by FAISS vector store) 
                   created in `process_financial_report`.
        model_id: The HuggingFace model repo ID to use for inference.
        
    Returns:
        conversational_retrieval_chain: An executable LangChain pipeline that takes 
        a dictionary with 'input' (user query) and 'chat_history' (conversation state)
        and returns the generated 'answer'.
    """
    hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_token:
        raise ValueError("HUGGINGFACEHUB_API_TOKEN environment variable is uninitialized.")

    # Base inference connection to HuggingFace serverless systems.
    # We use a very low temperature (0.1) to enforce strict factual constraints 
    # and prevent the model from hallucinating financial data.
    base_llm = HuggingFaceEndpoint(
        repo_id=model_id,
        max_new_tokens=1024,
        temperature=0.1, # Enforce factual constraint limits
        huggingfacehub_api_token=hf_token
    )
    
    # Wrap the base LLM to conform to standard conversational interaction expectations 
    # (handling HumanMessage, AIMessage formats) required by LangChain's chat APIs.
    chat_llm = ChatHuggingFace(llm=base_llm)

    # --- STAGE 1: CONTEXTUALIZATION (History-Aware Query Condensation) ---
    # Create a retriever that knows how to merge context history with new terms.
    # It takes the 'chat_history' and the new user 'input', and passes them through 
    # the 'context_aware_prompt' to the 'chat_llm'. The LLM outputs a reformulated,
    # standalone query (resolving pronouns like "them" or "it"). This standalone query 
    # is then passed to the underlying FAISS 'retriever' to fetch relevant chunks.
    history_aware_retriever = create_history_aware_retriever(
        chat_llm, retriever, context_aware_prompt
    )

    # --- STAGE 2: RETRIEVAL & RESPONSE GENERATION (Document Stuffing) ---
    # Create a document ingestion layer to parse found context into the final prompt.
    # This chain takes the documents retrieved by the 'history_aware_retriever' and 
    # "stuffs" them into the {context} variable of the 'financial_analyst_prompt'. 
    # The 'chat_llm' then reads this stuffed prompt and generates the final corporate answer.
    question_answer_chain = create_stuff_documents_chain(chat_llm, financial_analyst_prompt)

    # --- FINAL PIPELINE COMBINATION ---
    # Combine the history-aware retriever (Stage 1) and the question-answer generation (Stage 2)
    # into a single, seamless pipeline. When this chain is invoked via `chain.invoke(...)`, 
    # it executes Stage 1 followed automatically by Stage 2.
    conversational_retrieval_chain = create_retrieval_chain(
        history_aware_retriever, question_answer_chain
    )
    
    return conversational_retrieval_chain