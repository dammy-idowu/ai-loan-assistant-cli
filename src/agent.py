# src/agent.py
import os
import json
import hashlib
from typing import Optional, Dict, Any, Tuple
import joblib
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from ddgs import DDGS

# Import local modules for validation, RAG and model training
from src.validation import FEATURE_ORDER
from src.rag import search_local_documents
from train_model import train_and_save_model

# Load environment variables from .env file
load_dotenv()

# ChatOpenAI credentials setup
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
chat_model_name = os.getenv("CHAT_MODEL_NAME")

# Initialize the ChatOpenAI model with the loaded credentials
llm = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model=chat_model_name,
    temperature=0,
)


# Load saved model and compute SHA-256 fingerprint
MODEL_PATH = "models/loan_risk_model.joblib"
if not os.path.exists(MODEL_PATH):
    train_and_save_model(csv_path="data/access_bank_loans.csv", model_path=MODEL_PATH)

_model = joblib.load(MODEL_PATH)
with open(MODEL_PATH, "rb") as f:
    MODEL_SHA256 = hashlib.sha256(f.read()).hexdigest()[:12]


def run_saved_classifier_tool(current_case: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Executes the saved scikit-learn classifier and returns a secure proof of the prediction output"""
    if current_case is None:
        return {
            "error": "NO_ACTIVE_CASE",
            "message": "No case is loaded. Ask the user to run /case or type out a loan application description in the prompt",
        }

    ordered_row = {col: current_case[col] for col in FEATURE_ORDER}
    df_row = pd.DataFrame([ordered_row])

    pred_class = int(_model.predict(df_row)[0])
    probs = _model.predict_proba(df_row)[0]
    prob_high_risk = round(float(probs[1]), 4)

    payload = f"{MODEL_SHA256}|{json.dumps(ordered_row, sort_keys=True)}|{pred_class}|{prob_high_risk}"
    verification_sig = hashlib.sha256(payload.encode()).hexdigest()[:16]

    return {
        "predicted_class": pred_class,
        "meaning": "Higher Risk (1)" if pred_class == 1 else "Lower Risk (0)",
        "probability_high_risk": prob_high_risk,
        "features_used_in_order": ordered_row,
        "model_artifact_sha256": MODEL_SHA256,
        "verification_signature": verification_sig,
    }


@tool
def search_policy_documents(query: str) -> str:
    """Searches both local Access Bank documents (Salary-Advance-FAQs.pdf and loan_guide.txt) with page/section citations."""
    return search_local_documents(query)


@tool
def search_web(query: str) -> str:
    """Searches the public web for general financial benchmarks or context not covered by local documents."""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))
    if not results:
        return "No web results found."
    return "\n\n".join(
        [f"- {r.get('title', '')}: {r.get('body', '')} ({r.get('href', '')})" for r in results]
    )


SYSTEM_PROMPT = """You are the Access Bank Loan Assistant.
Follow these strict rules:
1. PREDICTIONS: Always call `predict_high_risk` when asked to run the model or assess the active case. Never guess a label.
   - If it returns NO_ACTIVE_CASE, tell the user to enter a case using `/case` or just type out a loan application description of the applicant (age, income, loan amount, credit score, years of employment and number of dependants).
   - If a user asks for how, or a sample case to know how to format their loan application description input, respond by telling them to use the following: (AGE, INCOME, LOAN AMOUNT, CREDIT SCORE, YEARS OF EMPLOYMENT, AND NUMBER OF DEPENDANTS) as criteria for loan eligibility assessment; or tell them to run `/sample` to load a pre-defined sample case.
   - When reporting a prediction, state the predicted class (0 = Lower Risk, 1 = Higher Risk), the probability, and include the `model_artifact_sha256` and `verification_signature` as proof it came from the saved model.
   - Explicitly explain that this Loan Assistant model prediction is an informational screening signal only and CANNOT determine a final lending decision (which requires human underwriting, income verification, and bank policy checks).
2. DOCUMENT QUESTIONS: Call `search_policy_documents` and cite evidence from BOTH local documents using their exact `[Source: filename (Page/Section)]` tags.
3. LIMITATIONS: Explicitly explain when local documents or general web search cannot establish a live personal loan interest rate or binding personal offer. This system should provide information on risk assessment, loan eligibility, local and international financial news, bank related information,and general finance AND NOT ON ANY OTHER DOMAIN (e.g., medical or legal). 
"""


# Store conversation history
_chat_history: list = []
MAX_HISTORY_MESSAGES = 10


def run_assistant_turn(user_input: str, current_case: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """Called directly by LoanAssistantCLI.handle_chat in main.py with multi-turn memory."""
    global _chat_history

    @tool
    def predict_high_risk() -> str:
        """Runs the saved loan risk classifier on the currently loaded 6-field + debt_ratio applicant case."""
        return json.dumps(run_saved_classifier_tool(current_case))

    tools_map = {
        "predict_high_risk": predict_high_risk,
        "search_policy_documents": search_policy_documents,
        "search_web": search_web,
    }

    llm_with_tools = llm.bind_tools(list(tools_map.values()))

    # Build prompt: System instructions + recent conversation history + new user message
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *_chat_history[-MAX_HISTORY_MESSAGES:],
        HumanMessage(content=user_input),
    ]

    ai_msg = llm_with_tools.invoke(messages)

    if not ai_msg.tool_calls:
        reply_text = str(ai_msg.content)
        _chat_history.extend([HumanMessage(content=user_input), ai_msg])
        return reply_text, "none (direct LLM response)"

    messages.append(ai_msg)
    tools_executed = []

    for tool_call in ai_msg.tool_calls:
        fn_name = tool_call["name"]
        fn_args = tool_call.get("args", {})
        tools_executed.append(fn_name)

        selected_tool = tools_map.get(fn_name)
        tool_output = selected_tool.invoke(fn_args) if selected_tool else "Unknown tool."

        messages.append(
            ToolMessage(
                content=str(tool_output),
                tool_call_id=tool_call["id"],
            )
        )

    final_msg = llm_with_tools.invoke(messages)
    reply_text = str(final_msg.content)

    # Save the user input and final assistant answer to memory for follow-up questions
    _chat_history.extend([HumanMessage(content=user_input), final_msg])

    return reply_text, ", ".join(tools_executed)

