import os
from flask import Flask, render_template, request, jsonify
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

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "")

    if not question:
        return jsonify({"answer": "Please enter a question."})

    prompt = f"""
You are a senior Linux system administrator.
Explain commands clearly.
Give examples.
Keep answers practical and safe.

Question: {question}
"""

    response = llm.invoke(prompt)

    return jsonify({"answer": response.content})

if __name__ == "__main__":
    # Only run Flask dev server locally
    app.run(host="0.0.0.0", port=5000, debug=True)