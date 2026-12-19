# Real Estate AI Assistant

**Developed by SarthTel Pvt. Ltd.**

An educational, working prototype of an **AI-Powered Real Estate Customer Enquiry and Sales Assistant** built for BCA students during a two-day, four-hour college workshop. It demonstrates how **Python**, **Google Gemini**, **LangGraph**, **Streamlit**, and **JSON file storage** work together to automate real estate customer enquiries, property recommendations, and lead capture.

---

## Table of Contents

1. [Business Problem & Solution](#1-business-problem--solution)
2. [System Architecture](#2-system-architecture)
3. [How the Technologies Work Together](#3-how-the-technologies-work-together)
4. [LangGraph AI Agent Workflow](#4-langgraph-ai-agent-workflow)
5. [Project Structure](#5-project-structure)
6. [Windows Setup & Installation](#6-windows-setup--installation)
7. [Obtaining & Configuring a Google Gemini API Key](#7-obtaining--configuring-a-google-gemini-api-key)
8. [Running the Application & Tests](#8-running-the-application--tests)
9. [Workshop Live Demonstration Guide](#9-workshop-live-demonstration-guide)
10. [Future Training Roadmap](#10-future-training-roadmap)

---

## 1. Business Problem & Solution

Real estate sales teams receive customer enquiries from websites, portals, advertisements, WhatsApp, and phone calls. Manually reading enquiries, filtering inventory, replying with matching options, and logging leads takes significant time.

This prototype automates the initial enquiry workflow:

- Understands natural-language customer enquiries (e.g., *"I need a 2 BHK flat in Mohali under 65 lakh"*).
- Extracts structured search parameters using **Google Gemini**.
- Validates whether enough details were given (asking a follow-up question instead of guessing).
- Searches real estate inventory stored in `data/properties.json` using Python business functions.
- Generates a grounded natural-language response strictly from matching JSON data.
- Automatically records the enquiry as a lead in `data/leads.json` for follow-up tracking in the dashboard.

---

## 2. System Architecture

```text
+-------------------------------------------------------------------+
|                        Streamlit Dashboard                        |
|  Overview  |  AI Customer Assistant  |  Properties  |  Leads      |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                        LangGraph AI Agent                         |
|  Extract -> Validate -> Search -> Generate Response -> Save Lead  |
+-------------------------------------------------------------------+
           |                      |                      |
           v                      v                      v
  +-----------------+   +-------------------+   +-------------------+
  | Google Gemini   |   | Property Search   |   | Lead Management   |
  | (via LangChain) |   | Tool (Python)     |   | Tool (Python)     |
  +-----------------+   +-------------------+   +-------------------+
                                  |                      |
                                  v                      v
                        +-------------------+   +-------------------+
                        |  properties.json  |   |    leads.json     |
                        +-------------------+   +-------------------+
```

Each layer is separated into its own package (`dashboard/`, `agent/`, `services/`, `data/`, `config/`) so the core Python services can be reused later in a FastAPI + MySQL backend without rewriting the business logic.

---

## 3. How the Technologies Work Together

| Layer | Technology | Role in This Prototype |
|---|---|---|
| **Frontend & Dashboard** | Streamlit (`app.py`, `dashboard/`) | Provides the 4-section responsive web UI, live metrics, filters, forms, and chat interface. |
| **AI Orchestration** | LangGraph (`agent/`) | Connects extraction, validation, conditional routing, tool invocation, response generation, and lead saving as an explicit state graph. |
| **Generative AI** | Google Gemini API via `langchain-google-genai` (`services/gemini_service.py`) | Converts unstructured customer messages into structured Pydantic requirements (`ExtractedRequirements`) and crafts conversational responses grounded in real JSON matches. |
| **Business Logic & Tools** | Plain Python (`services/property_service.py`, `services/lead_service.py`) | Framework-independent functions (`load_properties`, `search_properties`, `add_property`, `save_lead`, `update_lead_status`) with input validation. |
| **Data Persistence** | JSON Files (`data/properties.json`, `data/leads.json`) | Lightweight human-readable storage using atomic temp-file replacement (`services/storage.py`) to prevent file corruption. |

---

## 4. LangGraph AI Agent Workflow

Unlike a single-prompt chatbot, this assistant uses a multi-step **LangGraph `StateGraph`** defined in `agent/graph.py` with shared `RealEstateAgentState` (`agent/state.py`):

```text
                     [START]
                        |
                        v
        +-------------------------------+
        | Node 1: extract_requirements  |  (Gemini structured output)
        +-------------------------------+
                        |
              [route_after_extraction]
               /                    \
      (API error)                (Success)
             /                        \
            v                          v
          [END]         +-------------------------------+
                        | Node 2: validate_requirements |
                        +-------------------------------+
                                       |
                             [route_after_validation]
                              /                    \
                    (Missing info)              (Valid)
                            /                        \
                           v                          v
             +-----------------------+     +---------------------------+
             | Node 2b: ask_followup |     | Node 3: search_properties |
             +-----------------------+     +---------------------------+
                           |                          |
                           v                          v
                         [END]             +---------------------------+
                                           | Node 4: generate_response |
                                           +---------------------------+
                                                      |
                                            [route_after_response]
                                             /                  \
                                    (API error)              (Success)
                                           /                      \
                                          v                        v
                                        [END]          +-------------------+
                                                       | Node 5: save_lead |
                                                       +-------------------+
                                                                  |
                                                                  v
                                                                [END]
```

### Key Concepts Taught Through This Graph

- **State (`agent/state.py`)**: `RealEstateAgentState` is a dictionary passed from node to node containing the customer message, extracted requirements, matched properties, final response, saved lead record, and trace metadata.
- **Nodes (`agent/nodes.py`)**: Individual single-purpose Python functions (`extract_requirements_node`, `validate_requirements_node`, `ask_followup_node`, `search_properties_node`, `generate_response_node`, `save_lead_node`).
- **Conditional Edges (`agent/graph.py`)**:
  - `route_after_extraction`: Stops cleanly if the Gemini API key is missing or unreachable, without inventing responses or saving bogus data.
  - `route_after_validation`: Branches to `ask_followup` if location or property/budget details are missing, instead of guessing.
  - `route_after_response`: Saves the lead only after a valid response is generated.
- **Tool Execution**: `property_search_tool` and `lead_management_tool` are LangChain `@tool` wrappers around `search_properties()` and `save_lead()`.

---

## 5. Project Structure

```text
limit_workshop/
│
├── app.py                        # Main Streamlit application entry point & navigation
│
├── dashboard/                    # Streamlit UI pages
│   ├── __init__.py
│   ├── overview.py               # Section A: Overview Dashboard & KPI metrics
│   ├── assistant.py              # Section B: AI Customer Assistant + Agent Trace panel
│   ├── properties.py             # Section C: Properties table, filters, detail view & add form
│   └── leads.py                  # Section D: Customer Leads table, filters & status updates
│
├── agent/                        # LangGraph AI Agent
│   ├── __init__.py
│   ├── state.py                  # RealEstateAgentState TypedDict
│   ├── nodes.py                  # Workflow nodes and @tool wrappers
│   └── graph.py                  # StateGraph compilation & conditional routing
│
├── services/                     # Reusable Python business logic (UI & agent independent)
│   ├── __init__.py
│   ├── storage.py                # Safe atomic JSON file read/write helpers
│   ├── gemini_service.py         # Google Gemini integration & structured output
│   ├── property_service.py       # Property loading, search, lookup & creation
│   └── lead_service.py           # Lead loading, saving & status updates
│
├── data/                         # JSON persistence files
│   ├── properties.json           # 12 sample real estate listings (Mohali, Chandigarh, etc.)
│   └── leads.json                # Initial sample customer leads
│
├── config/
│   ├── __init__.py
│   └── settings.py               # Environment loading, branding, constants & INR formatting
│
├── tests/                        # Automated pytest suite
│   ├── __init__.py
│   ├── test_property_service.py
│   ├── test_lead_service.py
│   ├── test_gemini_service.py
│   ├── test_agent_workflow.py
│   └── test_dashboard_app.py
│
├── .streamlit/
│   └── config.toml               # Clean corporate Streamlit theme configuration
├── .env.example                  # Sample environment variables template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 6. Windows Setup & Installation

### Prerequisites

- **Python 3.11** (or compatible Python 3.11+ version) installed on Windows.
- Internet connection to install dependencies and reach the Google Gemini API.

### Step-by-Step Installation (PowerShell)

1. Open PowerShell inside the project folder (`d:\Industrial training\limit_workshop`):

   ```powershell
   cd "d:\Industrial training\limit_workshop"
   ```

2. Create a Python 3.11 virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   ```

3. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or invoke Python directly via `.\.venv\Scripts\python.exe`.)*

4. Install required dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 7. Obtaining & Configuring a Google Gemini API Key

1. Visit **Google AI Studio**: <https://aistudio.google.com/apikey>
2. Sign in with your Google account and click **Create API key**.
3. Copy `.env.example` to `.env` in the project root:

   ```powershell
   Copy-Item .env.example .env
   ```

4. Open `.env` in a text editor and replace `your_api_key_here` with your real key:

   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_TEMPERATURE=0.2
   ```

> **Security Note:** `.env` is listed in `.gitignore` so your API key is never committed to Git or shown in the dashboard.

---

## 8. Running the Application & Tests

### Start the Streamlit Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

*(Or if `.venv` is activated: `streamlit run app.py`.)*

Open the local URL printed in the terminal (usually `http://localhost:8501`).

### Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The test suite verifies property search & validation, safe JSON handling, lead persistence & duplicate prevention, Gemini error sanitization, LangGraph conditional routing, and Streamlit page interactions.

---

## 9. Workshop Live Demonstration Guide

Follow this 10-step classroom flow during the workshop:

1. **Launch the app** with `streamlit run app.py`.
2. **Overview Dashboard**: Point out the four live KPI cards (*Total Properties*, *Total Customer Leads*, *New Enquiries*, *Follow-ups Required*) and explain they are computed directly from `data/properties.json` and `data/leads.json`.
3. **Properties Management**: Show the 12 sample properties (`P001` Green Valley Homes, `P002` Silver Residency, etc.), test the Location/Budget filters, inspect a property detail card, and optionally add a sample property.
4. **Open AI Customer Assistant**: Show the sidebar status indicating whether `GOOGLE_API_KEY` is configured.
5. **Run the Main Demo Enquiry**: Click **"2 BHK Mohali (< ₹65L)"** or type:
   > `I need a 2 BHK flat in Mohali under 65 lakh.`
6. **Inspect the Agent Execution Details Expander**:
   - **Extracted Requirements**: Show how Gemini converted `"65 lakh"` into `max_budget: 6500000`, `location: "Mohali"`, `property_type: "Flat"`, `bedrooms: 2`.
   - **Workflow Steps**: Show Nodes 1 → 2 → 3 → 4 → 5 executing in sequence.
   - **Tool Invoked**: Highlight `property_search_tool` and `lead_management_tool`.
   - **Properties Found**: `2` (`P001` Green Valley Homes at ₹60 Lakh, `P002` Silver Residency at ₹63 Lakh).
7. **Demonstrate Conditional Validation (Missing Info)**: Click **"Missing Details (Follow-up)"** (`"Hi, I want to buy a property."`) and show Node 2 branching to a follow-up question without calling search or saving an incomplete lead.
8. **Demonstrate Site Visit Request**: Ask `"Please arrange a site visit for Green Valley Homes"` and highlight that the assistant confirms a **request** was noted (never claiming a human-confirmed booking).
9. **Customer Leads**: Navigate to **Customer Leads**, show the newly captured lead (`L005`), update its status (e.g., to *Contacted* or *Converted*), and save.
10. **Return to Overview Dashboard**: Show that *Total Customer Leads* and *Follow-ups Required* updated dynamically.

---

## 10. Future Training Roadmap

This workshop prototype intentionally omits production infrastructure so students can grasp the core AI architecture in 4 hours. Planned extensions in later training phases include:

- **One-Month Industrial Training**: FastAPI backend exposing `services/`, MySQL database persistence, authentication & user roles, multi-turn LangGraph memory, automated follow-up reminders, and ML-based lead scoring.
- **Six-Month Advanced Training**: Multi-agent orchestration, WhatsApp Business API & CRM integrations, human-in-the-loop approval workflows, Docker containerization, cloud deployment, monitoring, and production test suites.
