from datetime import datetime
from dotenv import load_dotenv
from typing_extensions import TypedDict

import gspread
from google.oauth2.service_account import Credentials

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# Load .env
load_dotenv()

# Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7
)

# Google Sheets
SCOPE = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive"
]
creds = Credentials.from_service_account_file("credentials.json", scopes=SCOPE)
client = gspread.authorize(creds)

sheet = client.open("EliteAgentLogs").sheet1  # must match exactly


# LangGraph state
class AgentState(TypedDict):
    input: str
    output: str


def agent_node(state: AgentState) -> AgentState:
    user_input = (state.get("input") or "").strip()

    if not user_input:
        return {"input": "", "output": "Please type your diet/nutrition question 🙂"}

    # -------- DIET ONLY GATE --------
    classify_prompt = f"""
Return ONLY one word: DIET or NOT_DIET.

DIET means: diet plans, nutrition, calories, macros, protein,
weight loss/gain, meal planning, healthy food, hydration.

User query:
{user_input}
"""
    try:
        label = llm.invoke(classify_prompt).content.strip().upper()
    except Exception as e:
        return {"input": user_input, "output": f"GEMINI_ERROR: {type(e).__name__}: {e}"}

    if "DIET" not in label or "NOT_DIET" in label:
        output = (
            "I only answer **diet/nutrition** related questions 🥗\n\n"
            "Example:\n"
            "- '21 male 170cm 70kg goal weight loss veg give 7-day plan'\n"
            "- 'How much protein do I need daily?'\n"
        )

        # Log to sheet (ONLY 3 columns now)
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            sheet.append_row([user_input, output, timestamp])
        except:
            pass

        return {"input": user_input, "output": output}

    # -------- DIET RESPONSE --------
    diet_prompt = f"""
You are a Diet & Nutrition assistant (India-friendly).

Rules:
- Answer ONLY diet/nutrition.
- If user asks for plan and details missing, ask for:
  age, gender, height, weight, goal, activity level, veg/non-veg.
- Avoid unsafe advice.
- If medical condition mentioned, add: "Consult a doctor/dietitian".

User:
{user_input}
"""
    try:
        result = llm.invoke(diet_prompt).content
    except Exception as e:
        result = f"GEMINI_ERROR: {type(e).__name__}: {e}"

    # Log to sheet (ONLY 3 columns)
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sheet.append_row([user_input, result, timestamp])
    except Exception as e:
        result += f"\n\n[SHEETS_LOG_FAILED: {type(e).__name__}: {e}]"

    return {"input": user_input, "output": result}


# Build graph
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_edge(START, "agent")
graph.add_edge("agent", END)
app = graph.compile()


# Terminal Chat Mode
if __name__ == "__main__":
    print("\n🥗 Diet Agent (type 'exit' to quit)\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in ["exit", "quit"]:
            print("Bye 👋")
            break

        out = app.invoke({"input": user_text, "output": ""})
        print("\nAgent:\n" + out["output"] + "\n")