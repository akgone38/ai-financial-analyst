# Prompt Engineering System (src/prompt_templates.py)
# When designing prompts for financial contexts using models like meta-llama/Meta-Llama-3-8B-Instruct, you must account for absolute strictness. Financial models must never infer or deduce trends not explicitly stated in the context text.

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# --- PROMPT A: CONTEXTUALIZATION PROMPT (Stage 1) ---
# Purpose: This prompt handles the memory management of the application. 
# It ensures that if a user says 'What were the risks?', and follows up in the next turn 
# with 'Summarize them', the retriever knows exactly what 'them' refers to.
# This prompt is passed to `create_history_aware_retriever` in `analyst_chain.py`.
# It forces the LLM to read the chat history and rewrite the user's latest ambiguous query 
# into a concrete, standalone search string (e.g., 'Summarize the risks discussed previously').
CONTEXTUALIZE_SYSTEM_PROMPT = """
Given a chat history and the latest user question which might reference context in the chat history, 
formulate a standalone question which can be understood without the chat history. 
Do NOT answer the question, just reformulate it if needed and otherwise return it exactly.
"""

# The ChatPromptTemplate struct wires the system instructions, the injected history variable, 
# and the raw human input variable into a final sequence of messages for the LLM to process.
context_aware_prompt = ChatPromptTemplate.from_messages([
    ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"), # This placeholder gets replaced by the actual array of past Human/AI messages
    ("human", "{input}"),                # The user's latest raw query
])

# --- PROMPT B: ANALYTICAL SYNTHESIS PROMPT (Stage 2) ---
# Purpose: This is the primary generation prompt that dictates how the final AI response looks and behaves.
# We strictly dictate structural boundaries to enforce corporate reporting styling and 
# mandate that the LLM only uses the injected factual {context} chunks (preventing hallucinations).
# This prompt is passed to `create_stuff_documents_chain` in `analyst_chain.py`.
ANALYST_SYSTEM_PROMPT = """
You are a senior AI Financial Analyst. Review the provided financial report segments and answer the user query.

Strict Operating Rules:
1. Base your answer ONLY on the provided context. If the information is not explicitly mentioned, state 'Data unavailable in provided document'.
2. Format answers using clear corporate styling: clear bold headings, structured bullet points, and explicit metric callouts.
3. Address structural categories directly when requested: Revenue Trends, Expenses, Risks, and Future Outlook.

Contextual Financial Report Data:
{context}
"""

# Similarly, this template injects the system prompt (with the raw document chunks stuffed inside {context}),
# re-injects the chat history (so the LLM remembers tone/flow), and applies the user's query to generate the final answer.
financial_analyst_prompt = ChatPromptTemplate.from_messages([
    ("system", ANALYST_SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])