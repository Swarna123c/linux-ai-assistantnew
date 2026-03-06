import os
from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found")

# Initialize LLM
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0
)

# Create Flask app
app = Flask(__name__)
app.secret_key = os.urandom(24)  # required for session

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"answer": "Please enter a question."})

    # Initialize session memory if it doesn't exist
    if "conversation" not in session:
        session["conversation"] = []

    # Build a compact conversation summary using previous messages only
    summary = ""
    for item in session["conversation"]:
        role = item["role"]
        content = item["content"]
        if role == "user":
            summary += f"Previous question: {content}\n"
        else:  # assistant
            summary += f"Previous answer summary: {content[:150]}...\n"  # first 150 chars

    # Build the prompt using only previous conversation (not including current question yet)
    prompt = f"""
You are a senior Linux system administrator helping students learn Linux.

Always respond using this structure when answering Linux-related questions:

Explanation:
Explain the Linux concept clearly.

Command Example:
Provide a real Linux command inside a markdown code block if applicable.

What It Does:
Explain what the command does.

Tips:
Provide a practical Linux system administration tip.

Related Commands:
Suggest 2–4 related Linux commands when relevant.

Rules:
- Focus ONLY on Linux, shell commands, system administration, or related tools.
- If a question is NOT related to Linux, politely say:
  "I'm a Linux system administrator and can only answer Linux-related questions. Please ask a Linux question."
- Do NOT provide any extra information about unrelated topics.
- Keep answers beginner friendly.
- Provide real commands.
- Avoid destructive commands unless specifically requested.

Previous conversation context:
{summary}

Current question: {question}
"""

    # Invoke the LLM
    response = llm.invoke(prompt)

    # Now append the current user question and assistant response to session memory
    session["conversation"].append({"role": "user", "content": question})
    session["conversation"].append({"role": "assistant", "content": response.content})

    return jsonify({"answer": response.content})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)