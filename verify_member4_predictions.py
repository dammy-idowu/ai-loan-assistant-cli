"""
Member 4 acceptance check:
- Runs the saved classifier through a real LangChain agent tool.
- Compares each agent-tool result with direct saved-model prediction.
- Uses two fictional cases only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from member4_prediction_tool import (
    create_prediction_tool,
    predict_case,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

FICTIONAL_CASES = [
    {
        "case_name": "Sample case from challenge",
        "age": 35,
        "income": 300000,
        "loan_amount": 1800000,
        "credit_score": 650,
        "employment_years": 7,
        "num_dependants": 2,
    },
    {
        "case_name": "Second fictional case",
        "age": 29,
        "income": 180000,
        "loan_amount": 3240000,
        "credit_score": 590,
        "employment_years": 5,
        "num_dependants": 3,
    },
]

SYSTEM_PROMPT = """
You are an assistant for an unofficial classroom programming exercise.
A tool named predict_current_case is available.
When asked to run the model, you MUST call predict_current_case.
Never calculate, guess, or invent the class yourself.
Explain class 1 as a higher-risk estimate and class 0 as a lower-risk estimate.
A class is not a probability, lending decision, approval, rejection, or eligibility result.
Use only fictional numerical case values. Do not ask for names, BVNs, phone numbers,
account numbers, passwords, or other personal identifiers.
"""


def run_one_case(llm, case_record: dict) -> bool:
    case_name = case_record["case_name"]
    case = {key: value for key, value in case_record.items() if key != "case_name"}

    print("\n" + "=" * 72)
    print(case_name)
    print("=" * 72)
    print("Six fictional inputs:", json.dumps(case, ensure_ascii=False))

    # Direct prediction from the same saved model is the reference result.
    direct = predict_case(case)

    # The no-argument tool is bound to the active case so the LLM cannot alter it.
    prediction_tool = create_prediction_tool(case)
    agent = create_agent(
        model=llm,
        tools=[prediction_tool],
        system_prompt=SYSTEM_PROMPT,
    )

    response = agent.invoke({
        "messages": [{
            "role": "user",
            "content": (
                "Run the saved loan-risk classifier on my current fictional case. "
                "You must call the prediction tool and explain the returned class."
            ),
        }]
    })

    messages = response.get("messages", [])
    tool_calls_seen = []
    tool_result = None
    final_answer = ""

    for message in messages:
        # AI messages expose actual tool calls here.
        for call in getattr(message, "tool_calls", []) or []:
            tool_calls_seen.append(call.get("name", "unknown"))

        # ToolMessage contains the result returned by the Python tool.
        if getattr(message, "name", None) == "predict_current_case":
            content = getattr(message, "content", "")
            if isinstance(content, str):
                tool_result = json.loads(content)

        # Keep the last assistant message as the user-facing explanation.
        if type(message).__name__ == "AIMessage":
            content = getattr(message, "content", "")
            if isinstance(content, str) and content.strip():
                final_answer = content

    print("\nDIRECT SAVED-MODEL RESULT")
    print("Feature order:", direct["feature_order"])
    print("Debt ratio:", direct["debt_ratio"])
    print("Predicted class:", direct["prediction"])
    print("Meaning:", direct["class_meaning"])

    print("\nAGENT TOOL EVIDENCE")
    print("Actual tool calls:", tool_calls_seen or "NO TOOL CALL RECORDED")

    if tool_result is None:
        print("Tool result: NOT FOUND")
        if final_answer:
            print("Agent answer:", final_answer)
        print("CHECK: FAIL — the agent did not return the prediction tool result.")
        return False

    print("Tool returned class:", tool_result["prediction"])
    print("Tool returned six inputs:", json.dumps(tool_result["case_inputs"]))
    print("Agent explanation:", final_answer or "(No final text response)")

    label_matches = tool_result["prediction"] == direct["prediction"]
    inputs_match = tool_result["case_inputs"] == direct["case_inputs"]
    ratio_matches = tool_result["debt_ratio"] == direct["debt_ratio"]
    call_recorded = "predict_current_case" in tool_calls_seen

    passed = label_matches and inputs_match and ratio_matches and call_recorded
    print(
        "CHECK:",
        "PASS — actual agent tool call matches the direct saved model."
        if passed else
        "FAIL — investigate tool call, input order, ratio, or model output."
    )
    return passed


def main() -> int:
    if not os.getenv("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY is missing from the project's .env file.")
        return 2

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        temperature=0,
    )

    results = []
    for case in FICTIONAL_CASES:
        try:
            results.append(run_one_case(llm, case))
        except Exception as exc:
            print(f"\nERROR while checking {case['case_name']}: {type(exc).__name__}: {exc}")
            results.append(False)

    print("\n" + "=" * 72)
    print(f"FINAL RESULT: {sum(results)}/{len(results)} fictional cases passed.")
    print("A PASS requires an actual predict_current_case tool call and an exact match")
    print("with direct prediction from the saved classifier.")
    print("=" * 72)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
