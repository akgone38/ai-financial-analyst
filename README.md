# AI Financial Report Analyst

An automated, conversational Retrieval-Augmented Generation (RAG) system designed to ingest complex corporate financial reports (PDFs) and handle multi-turn, context-aware client interactions. 

Unlike basic document search engines, this system maintains a persistent conversation memory state, allowing it to accurately resolve follow-up questions, handle coreferences (e.g., "it", "these risks", "this trend"), and synthesize progressive summaries over the course of a conversation.

---

## 🎯 Example Output (Multi-Turn Conversation in Action)

*Here is an actual trace from the application demonstrating its ability to remember context across multiple questions. Notice how Turn 3 successfully merges the context of Turns 1 and 2:*

```text
[Turn 1] Client Question: 'What are the main revenue drivers and growth metrics discussed in the report?'

AI Analyst Response:
**Revenue Trends**

The main revenue drivers and growth metrics discussed in the report are as follows:

* **Segment Performance**: The report highlights the performance of each reportable segment, including:
        + Americas: Net sales decreased 4% or $7.1 billion during 2023 compared to 2022 due to lower net sales of iPhone and Mac, partially offset by higher net sales of Services.
        + Europe: Net sales decreased 1% or $824 million during 2023 compared to 2022.
        + Greater China: Net sales decreased 2% or $641 million during 2023 compared to 2022.
        + Japan: Net sales decreased 7% or $720 million during 2023 compared to 2022.
        + Rest of Asia Pacific: Net sales increased 1% or $240 million during 2023 compared to 2022.
* **Total Net Sales**: The company's total net sales decreased 3% or $10.7 billion during 2023 compared to 2022.
* **Growth Metrics**: The report mentions the following growth metrics:
        + 2023 net sales growth: (3%)
        + 2022 net sales growth: 8%
        + 2021 net sales growth: Not explicitly mentioned

Note that the report does not provide detailed information on the growth metrics for each segment, only the overall company performance.
------------------------------------------------------------

[Turn 2] Client Question: 'What operational or market risks did leadership flag as threats?'

AI Analyst Response:
**Risks**

Leadership flagged the following operational and market risks as threats:

* **Disruptions to Operations**: The report highlights the potential for disruptions to the company's operations, including:
        + Industrial accidents at suppliers' facilities, which could result in serious injuries or loss of life, disruption to the company's business, and harm to its reputation.
        + Major public health issues, such as pandemics, which could have a negative impact on consumer confidence and spending, and disrupt the company's operations, supply chain, and sales.
* **Trade and International Disputes**: The report mentions the potential for trade and international disputes to escalate, leading to more severe and restrictive measures that could materially adversely affect the company's business.
* **Inadequate Business Continuity and Disaster Recovery Planning**: The report notes that the company's or its vendors' business continuity and disaster recovery planning may not be sufficient for all eventualities, which could disrupt the company's operations, supply chain, and sales.
* **Losses or Unauthorized Access to Confidential Information**: The report highlights the potential for losses or unauthorized access to confidential information, including personal information, which could subject the company to significant reputational, financial, legal, and operational consequences.

These risks are considered material threats to the company's business, reputation, results of operations, and financial condition.
------------------------------------------------------------

[Turn 3] Client Question: 'Can you synthesize both summaries we just discussed into a brief executive overview?'

AI Analyst Response:
**Executive Overview**

Our company's financial performance is expected to fluctuate, with net sales and results of operations varying across segments, products, and services. While our total net sales decreased 3% in 2023 compared to 2022, we face several operational and market risks that could impact our business, reputation, results of operations, and financial condition.

These risks include disruptions to our operations, trade and international disputes, inadequate business continuity and disaster recovery planning, and losses or unauthorized access to confidential information. These threats could have a material and adverse effect on our business, reputation, results of operations, and financial condition.

As a result, we must remain vigilant in managing these risks and continue to adapt to a rapidly changing business environment. Our ability to effectively stimulate demand for our products and services, respond to global product pricing pressures, and maintain our competitive edge will be crucial to our future success.
```

---

## 🏗️ Deep-Dive Architecture: Multi-Turn RAG Pipeline

When dealing with a multi-turn conversation over a document, a naive RAG pipeline fails. For example, if a user asks *"What were the market risks?"* and follows up with *"Can you summarize them?"*, a standard retriever will search the vector store for the literal text *"Can you summarize them?"*. This yields irrelevant results because the keyword "them" holds no semantic weight in the vector index.

To solve this, this system utilizes a **Two-Stage State-Aware RAG Pipeline** powered by LangChain's Expression Language (LCEL).
```
STAGE 1: CONTEXTUALIZATION (History-Aware Query Condensation)
┌─────────────────────────────────────────────────────────────┐
│  [Raw User Input] + [Conversation History (Memory Cache)]   │
└──────────────────────────────┬──────────────────────────────┘
│ Passed to LLM with
│ Contextualization Prompt
▼
┌─────────────────────────────────┐
│  [Standalone Contextual Query]  │
└────────────────┬────────────────┘
│
▼
STAGE 2: RETRIEVAL & RESPONSE GENERATION
│
┌───────────────────────┴───────────────────────┐
▼                                               ▼
┌──────────────┐                               ┌──────────────┐
│ Vector Store │                               │ Prompt Engine│
│ (FAISS Index)│                               │ (Analyst Sys)│
└──────┬───────┘                               └──────┬───────┘
│ Semantic Match                                │
│ (Top-K Chunks)                                │ Injects
▼                                               ▼ Chunks
┌──────────────┐                               ┌──────────────┐
│  Financial   ├──────────────────────────────►│ Final Context│
│ Context Text │                               │    Prompt    │
└──────────────┘                               └──────┬───────┘
│
▼
┌──────────────────┐
│ ChatHuggingFace  │
│ (Llama-3-8B-Inst)│
└────────┬─────────┘
│
▼
┌──────────────────┐
│ Structured Res   │
│ (Heading/Bullets)│
└──────────────────┘
```
---

## 📊 Detailed Data Flow Breakdown

### Stage 1: The Contextualization Step
Before searching the vector database, the raw user query must be re-engineered to encapsulate the entire conversational state.

1. **State Injection:** The system pulls the history cache array containing prior `HumanMessage` and `AIMessage` objects.
2. **LLM Condensation:** The history and the new raw query are fed into `create_history_aware_retriever`. 
3. **Coreference Resolution:** The LLM evaluates pronouns and implicit references to construct a fully explicit, standalone search query.

**Example Evolution:**
* *Turn 1 User:* "What is the revenue growth this year?" $\rightarrow$ **Query:** "What is the revenue growth this year?"
* *Turn 2 User:* "What operational risks did they highlight?" $\rightarrow$ **Query:** "What operational risks did the company highlight in the financial report?"
* *Turn 3 User:* "Combine **both** into an overview." $\rightarrow$ **Query:** "Provide a combined summary of the company's revenue growth this year and the operational risks highlighted in the financial report."

---

### Stage 2: Semantic Retrieval and Document Stuffing
Once a clean standalone query is generated, the pipeline executes the actual retrieval and extraction loop.

1. **Vector Index Querying:** The standalone query is vectorized using `sentence-transformers/all-MiniLM-L6-v2`. A similarity search is executed against the local `FAISS` memory pool, returning the top $k=3$ most relevant textual document segments.
2. **Context Stuffing:** LangChain's `create_stuff_documents_chain` handles compilation. It takes the text from those 3 raw document chunks and injects them cleanly into the `{context}` variable defined inside the primary analytical prompt.
3. **Grounded Generation:** The compiled prompt (System guidelines + Document Context + Chat History + Current Query) is delivered to the `meta-llama/Meta-Llama-3-8B-Instruct` model. Because the temperature is set tightly to `0.1`, the model generates a factual answer strictly constrained by the injected context blocks.

---

## 🛠️ Codebase Component Mapping & Flow

The system is broken down into modular components that orchestrate the entire lifecycle from static document to interactive conversation.

### 1. Document Ingestion (`src/document_processor.py`)
Before answering questions, the system must process the target financial document (e.g., `data/financial_report.pdf`):
*   **Loading & Chunking:** It uses LangChain's `PyPDFLoader` to read the document. It then splits the text using a `RecursiveCharacterTextSplitter`. The chunks are specifically sized (800 tokens with a 150-token overlap) to ensure that tables and vital accounting numbers are not severed across chunks.
*   **Vectorization:** It uses the `sentence-transformers/all-MiniLM-L6-v2` embedding model to convert the text chunks into mathematical vectors, which are then stored in a fast, in-memory **FAISS** vector store. This returns a `retriever` object.

### 2. Multi-Turn RAG Pipeline (`src/analyst_chain.py` & `src/prompt_templates.py`)
To handle follow-up questions, the system uses a two-stage LangChain pipeline built inside `build_analyst_system()`:
*   **Stage 1: Contextualization (`history_aware_retriever`)** 
    Instead of directly searching for the user's raw query, the pipeline first passes the user's input and the conversation history cache to the LLM using the `context_aware_prompt` (from `prompt_templates.py`). The LLM resolves any pronouns or implicit references to generate a **standalone search query**.
*   **Stage 2: Retrieval & Synthesis (Document Stuffing)**
    The standalone query is used by the `retriever` to search the FAISS vector store, retrieving the top 3 most relevant textual chunks. These chunks are injected into the `financial_analyst_prompt` (from `prompt_templates.py`), which imposes strict "corporate guardrails." The prompt explicitly instructs the LLM to only use the provided context and to state "Data unavailable" rather than hallucinate numbers. Finally, this combined context is sent to the **Llama-3 (8B Instruct)** model to generate a structured, bulleted response.

### 3. Application Loop (`app.py`)
This is the main orchestrator that runs the pipeline. It initializes the document vector store, builds the chain, and maintains the `chat_session_history` array (a list of `HumanMessage` and `AIMessage` objects) across a simulated conversational loop. On each turn, it passes the latest user query and the full history into the pipeline, receiving and printing the generated response.

---

## 🚀 Setting Up & Running the System

### Prerequisites
Ensure your Python environment is initialized and your HuggingFace user account has been granted gated model repository access permissions to the Llama-3 family on the Hugging Face Hub.

### Execution Instructions

Follow these steps in your terminal to set up and run the AI Financial Analyst:

**1. Clone the repository and navigate into it:**
```bash
git clone <your-repo-url>
cd ai-financial-analyst
```

**2. Create and activate a Python virtual environment:**
*On macOS/Linux:*
```bash
python3 -m venv venv
source venv/bin/activate
```
*On Windows:*
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install the required dependencies:**
```bash
pip install -r requirements.txt
```

**4. Prepare your data and environment variables:**
*   Ensure your target PDF is located at: `data/financial_report.pdf`
*   Create a `.env` file in the root directory and add your Hugging Face token:
    ```env
    HUGGINGFACEHUB_API_TOKEN=hf_your_actual_access_token_here
    ```

**5. Run the application:**
```bash
python app.py
```