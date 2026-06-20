# RAG-Empowered Multi-Agent Debate System
## Executive Summary & Quick Reference

---

## 🎯 Project at a Glance

| Aspect | Details |
|---|---|
| **Project Name** | RAG-Empowered Multi-Agent Debate System (Zero-Cost Architecture) |
| **Core Objective** | Build a stateful multi-agent system where two AI agents debate user topics using RAG-grounded evidence, overseen by a neutral adjudicator |
| **Duration** | 4 weeks (4 phases) |
| **Team Size** | 1 Senior Engineer |
| **Budget** | $0 (free-tier APIs only) |
| **Architecture Pattern** | Event-driven state machine (LangGraph) + Document retrieval (ChromaDB) + Multi-provider LLM orchestration |

---

## 🔑 Key Innovation Points

### 1. **Zero-Cost Production Stack**
✅ No paid API subscriptions required  
✅ Groq Free Tier (Llama 3/Mixtral) - 30 req/min  
✅ Google Gemini Free Tier (gemini-1.5-flash) - 15 req/min  
✅ ChromaDB local vector store (no external embedding APIs)  
✅ HuggingFace local embeddings (`all-MiniLM-L6-v2`)  

### 2. **Evidence-Grounded Argumentation**
✅ Agents query ChromaDB for empirical evidence  
✅ All arguments include structured citations (document ID + excerpt)  
✅ Evidence audit trail for transparency  
✅ Automatic evaluation of citation accuracy by Adjudicator  

### 3. **Sophisticated State Management**
✅ LangGraph provides deterministic turn-by-turn orchestration  
✅ Full conversation history maintained in state object  
✅ Checkpoint/resume capability for fault tolerance  
✅ Auditability: all queries, errors, citations logged  

### 4. **Comparative LLM Integration**
✅ Agent 1 uses Groq (open-weight Llama 3)  
✅ Agent 2 uses Google Gemini (proprietary, high-quality)  
✅ Easy swapping of models to benchmark performance  
✅ Graceful error handling for different API failure patterns  

### 5. **Enterprise-Grade Code Quality**
✅ Modular architecture (separate graph, agents, tools, prompts)  
✅ Prompt decoupling (all prompts in YAML/JSON, not hardcoded)  
✅ >70% test coverage with unit + integration tests  
✅ Full type hints (Python 3.10+, Pydantic, TypedDict)  
✅ Comprehensive error handling + rate-limit resilience  

---

## 📊 System Architecture (High-Level)

```
┌─────────────────────────────────────────────────────────────┐
│                  Streamlit Web UI                           │
│         (Setup, Live View, Results, Analytics)              │
└────────────────────┬────────────────────────────────────────┘
                     │ HTTP
                     ↓
┌─────────────────────────────────────────────────────────────┐
│           FastAPI Backend (REST API Layer)                  │
│      /debate/*, /kg/*, /metrics/*, /health                  │
└────────────────────┬────────────────────────────────────────┘
                     │ Orchestration
                     ↓
        ┌────────────────────────────┐
        │   LangGraph State Machine   │
        │  (6 nodes, conditional edge)│
        └────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        ↓            ↓            ↓
    Proponent    Opponent    Adjudicator
   (Groq Llama) (Gemini)    (Evaluator)
        │            │            │
        └────────────┼────────────┘
                     │
                     ↓
        ┌────────────────────────────┐
        │     RAG Tool Layer          │
        │  query_vector_db()          │
        │  format_citation()          │
        └────────────────────────────┘
                     │
                     ↓
        ┌────────────────────────────┐
        │   ChromaDB Vector Store     │
        │  (384-dim HF embeddings)    │
        │  (Local, persistent)        │
        └────────────────────────────┘
```

---

## 📈 Debate Execution Flow

```
1. USER INITIATES DEBATE
   Topic: "Should AI be regulated?"
   Models: Proponent (Groq), Opponent (Gemini)
   Max Turns: 6

2. TURN 0: PROPONENT OPENING
   - Query ChromaDB: "AI regulation benefits"
   - Retrieve top-5 documents
   - Call Groq LLM with system prompt + few-shots + evidence
   - Output: Opening argument with 2-3 citations

3. TURN 1: OPPONENT RESPONSE
   - Read Proponent's argument
   - Query ChromaDB: "AI regulation risks"
   - Call Gemini LLM with critical analysis instructions
   - Output: Rebuttal with counter-evidence

4. TURN 2: PROPONENT COUNTER
   - Read Opponent's rebuttal
   - Identify logical gaps
   - Query ChromaDB for addressing counter-arguments
   - Call Groq LLM
   - Output: Counter-rebuttal with reinforced evidence

5. TURN 3: OPPONENT FINAL
   - Similar flow to Turn 2

6. TURN 4: PROPONENT SUMMARY
   - Recap strongest points
   - Cite key evidence again

7. TURN 5: ADJUDICATOR EVALUATION
   - Read full conversation_history
   - Load evaluation rubric prompt
   - Score on 5 dimensions:
     - Logical Coherence (0-10)
     - Evidence Quality (0-10)
     - Persuasiveness (0-10)
     - Counter-Argument Engagement (0-10)
     - RAG Utilization (0-10)
   - Output: Structured JSON with winner + rationale

8. DEBATE COMPLETED
   - Archive state to disk
   - Display results in Streamlit UI
```

---

## 🛠 Technical Stack Details

| Layer | Technology | Why? |
|-------|-----------|------|
| **Orchestration** | LangGraph | Native cycle support, state management, testable |
| **Framework** | LangChain | Unified tool binding, prompt templates, document loaders |
| **LLM 1** | Groq (Llama 3) | Free tier, fast inference, open-weight, reproducible |
| **LLM 2** | Google Gemini | Free tier, high quality, different architecture, diverse perspective |
| **Vector DB** | ChromaDB | Lightweight, local, no external deps, persistent storage |
| **Embeddings** | HuggingFace (all-MiniLM-L6-v2) | Local, cost-free, 384-dim adequate for semantic search |
| **Backend** | FastAPI | Async, auto-docs, minimal overhead, production-ready |
| **Frontend** | Streamlit | Rapid iteration, reactive UI, no JavaScript required |
| **Containerization** | Docker + Compose | Multi-service orchestration, reproducible deployment |
| **Testing** | pytest | Industry standard, fixtures, mocking support |
| **Logging** | Python logging | Structured, centralized, no external service |

---
