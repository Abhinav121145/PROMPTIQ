from fastapi import FastAPI, Header
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import tiktoken
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import time
import hashlib
import re
import json
from dotenv import load_dotenv

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# AUTH
from jose import jwt, JWTError
from passlib.context import CryptContext
from datetime import datetime, timedelta

# ---------------- INIT ----------------
load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---------------- AUTH CONFIG ----------------
SECRET_KEY = "tokenscope_secret"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

USERS_FILE = "users.json"

if os.path.exists(USERS_FILE):
    with open(USERS_FILE, "r") as f:
        fake_users_db = json.load(f)
else:
    fake_users_db = {}

prompt_history = []

def hash_password(password):
    password = hashlib.sha256(password.encode()).hexdigest()
    return pwd_context.hash(password)

def verify_password(plain, hashed):
    plain = hashlib.sha256(plain.encode()).hexdigest()
    return pwd_context.verify(plain, hashed)

def create_token(username: str):
    payload = {
        "sub": username,
        "exp": datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(token: str):
    try:
        jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return True
    except JWTError:
        return False

# ---------------- MODELS ----------------
class PromptRequest(BaseModel):
    prompt: str
    edge_mode: bool = True

class CompareRequest(BaseModel):
    prompt1: str
    prompt2: str

# ---------------- AUTH ENDPOINTS ----------------
@app.post("/register")
def register(req: PromptRequest):

    try:
        username, password = req.prompt.split(":")

    except:
        return {"error": "Use username:password format"}

    if username in fake_users_db:
        return {"error": "User exists"}

    fake_users_db[username] = hash_password(password)

    with open(USERS_FILE, "w") as f:
        json.dump(fake_users_db, f)

    return {"message": "User created"}

@app.post("/login")
def login(req: PromptRequest):

    try:
        username, password = req.prompt.split(":")

    except:
        return {"error": "Invalid format"}

    user = fake_users_db.get(username)

    if not user or not verify_password(password, user):
        return {"error": "Invalid credentials"}

    token = create_token(username)

    return {"access_token": token}

# ---------------- TOKEN COUNT ----------------
def count_tokens(text):

    enc = tiktoken.get_encoding("cl100k_base")

    return len(enc.encode(text))

# ---------------- EDGE ----------------
def local_edge_response(prompt):

    if len(prompt.split()) < 4:
        return "⚡ Edge Mode: Add more details for better results."

    if "define" in prompt.lower():
        return "⚡ Edge Mode: Please specify context."

    return None

# ---------------- TF-IDF ----------------
STOPWORDS = {
    "the","is","in","and","with","a","an","to",
    "of","for","on","at","by","please","can","try"
}

def get_token_importance(text):

    words = text.split()

    if len(words) < 2:
        return {word: 1.0 for word in words}

    vectorizer = TfidfVectorizer()

    X = vectorizer.fit_transform(words)

    base_scores = dict(
        zip(
            vectorizer.get_feature_names_out(),
            X.toarray().sum(axis=0)
        )
    )

    scores = {}

    for i, word in enumerate(words):

        w = word.lower()

        score = base_scores.get(w, 0)

        if i == len(words) - 1:
            score += 0.3

        score += len(word) * 0.02

        if w in STOPWORDS:
            score *= 0.1

        scores[word] = round(score, 3)

    return scores

# ---------------- VISUALIZATION ----------------
def prepare_visualization_data(text, scores):

    words = text.split()

    visualization = []

    for word in words:

        score = scores.get(word, 0)

        level = (
            "high" if score > 0.3
            else "medium" if score > 0.12
            else "low"
        )

        visualization.append({
            "word": word,
            "score": score,
            "level": level
        })

    return visualization

# ---------------- TRIM ----------------
def trim_prompt(text, scores):

    words = text.split()

    trimmed = [
        w for w in words
        if w.lower() not in STOPWORDS
        and (scores.get(w, 0) > 0.12 or len(w) > 4)
    ]

    if len(trimmed) < 2:
        trimmed = words

    return " ".join(trimmed)

# ---------------- ML + NLP OPTIMIZATION ----------------

# 1. Prompt Cleaning
def clean_prompt(prompt):

    prompt = re.sub(r'\s+', ' ', prompt).strip()

    prompt = re.sub(r'[!?]{2,}', '!', prompt)

    return prompt

# 2. Intent Detection
def detect_intent(prompt):

    p = prompt.lower()

    coding_keywords = [
        "code", "program", "python", "java",
        "api", "function", "bug", "fix",
        "html", "css", "javascript", "react",
        "backend", "frontend", "database"
    ]

    writing_keywords = [
        "essay", "article", "blog",
        "paragraph", "story"
    ]

    summary_keywords = [
        "summarize", "summary",
        "short note", "brief"
    ]

    email_keywords = [
        "email", "mail", "formal letter"
    ]

    if any(word in p for word in coding_keywords):
        return "coding"

    elif any(word in p for word in writing_keywords):
        return "writing"

    elif any(word in p for word in summary_keywords):
        return "summary"

    elif any(word in p for word in email_keywords):
        return "email"

    return "general"

# 3. Prompt Enhancement
def enhance_prompt(prompt, intent):

    if len(prompt.split()) < 5:
        prompt = "Explain in detail: " + prompt

    if intent == "coding":
        prompt += "\nProvide clean and well-commented code."

    elif intent == "writing":
        prompt += "\nProvide a structured and detailed explanation."

    elif intent == "summary":
        prompt += "\nKeep the response concise and clear."

    elif intent == "email":
        prompt += "\nWrite in a professional email format."

    return prompt

# 4. Context Injection
def inject_context(prompt, intent):

    context = f"""
You are an AI assistant.

Intent Type: {intent}

Provide a clear, accurate, and structured response.
"""

    return context + "\n\nUser Prompt:\n" + prompt

# Final Optimization Pipeline
def optimize_prompt_ml(prompt):

    cleaned = clean_prompt(prompt)

    intent = detect_intent(cleaned)

    enhanced = enhance_prompt(cleaned, intent)

    final_prompt = inject_context(enhanced, intent)

    return {
        "final_prompt": final_prompt,
        "intent": intent,
        "cleaned_prompt": cleaned,
        "enhanced_prompt": enhanced
    }

# ---------------- CORE ----------------
def analyze_prompt_logic(prompt, edge_mode=True):

    start_time = time.time()

    importance_scores = get_token_importance(prompt)

    trimmed_prompt = trim_prompt(
        prompt,
        importance_scores
    )

    # EDGE DECISION
    if edge_mode:

        local = local_edge_response(trimmed_prompt)

        if local:
            return {
                "metrics": {
                    "prompt_tokens": count_tokens(prompt),
                    "final_tokens": count_tokens(trimmed_prompt),
                    "response_tokens": 0,
                    "total_tokens": count_tokens(trimmed_prompt),
                    "cost_estimate": 0,
                    "tokens_saved": count_tokens(prompt) - count_tokens(trimmed_prompt),
                    "savings_percent": 0
                },

                "rag_breakdown": {
                    "system": 56,
                    "context": 409,
                    "query": count_tokens(trimmed_prompt)
                },

                "analysis": {
                    "importance_scores": importance_scores,
                    "trimmed_prompt": trimmed_prompt,
                    "visualization": prepare_visualization_data(
                        prompt,
                        importance_scores
                    )
                },

                "response": local,

                "latency": round(
                    time.time() - start_time,
                    3
                )
            }

    # ---------------- ML + NLP OPTIMIZATION ----------------

    optimized_data = optimize_prompt_ml(
        trimmed_prompt if edge_mode else prompt
    )

    final_prompt = optimized_data["final_prompt"]

    # ---------------- GROQ RESPONSE ----------------

    try:

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "user",
                    "content": final_prompt
                }
            ]
        )

        reply = response.choices[0].message.content

    except Exception as e:

        reply = f"Cloud Error: {str(e)}"

    # ---------------- METRICS ----------------

    orig_t = count_tokens(prompt)

    final_t = count_tokens(final_prompt)

    resp_t = count_tokens(reply)

    savings_pct = round(
        ((orig_t - final_t) / orig_t) * 100,
        1
    ) if orig_t else 0

    # ---------------- RESPONSE ----------------

    history_entry = {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "original_prompt": prompt,
        "optimized_prompt": final_prompt,
        "intent": optimized_data["intent"],
        "edge_mode": edge_mode,
        "response": reply,
        "metrics": {
            "prompt_tokens": orig_t,
            "final_tokens": final_t,
            "response_tokens": resp_t,
            "total_tokens": final_t + resp_t
        }
    }

    prompt_history.append(history_entry)

    return {

        "metrics": {
            "prompt_tokens": orig_t,
            "final_tokens": final_t,
            "response_tokens": resp_t,
            "total_tokens": final_t + resp_t,
            "cost_estimate": round(
                (final_t + resp_t) * 0.000001,
                6
            ),
            "tokens_saved": orig_t - final_t,
            "savings_percent": savings_pct
        },

        "rag_breakdown": {
            "system": 56,
            "context": 409,
            "query": final_t
        },

        "analysis": {

            "importance_scores": importance_scores,

            "trimmed_prompt": trimmed_prompt,

            "visualization": prepare_visualization_data(
                prompt,
                importance_scores
            ),

            "cleaned_prompt": optimized_data["cleaned_prompt"],

            "enhanced_prompt": optimized_data["enhanced_prompt"],

            "intent_detected": optimized_data["intent"],

            "optimization_method": "Local ML + NLP"
        },

        "response": reply,

        "latency": round(
            time.time() - start_time,
            3
        )
    }

# ---------------- PDF ----------------
def generate_pdf(data, filename="promptiq_report.pdf"):

    if os.path.exists(filename):
        os.remove(filename)

    doc = SimpleDocTemplate(filename)

    styles = getSampleStyleSheet()

    content = [
        Paragraph(
            "PromptIQ Edge-Hybrid Report",
            styles["Title"]
        ),

        Spacer(1, 12),

        Paragraph(
            f"Prompt: {data['original_prompt']}",
            styles["Normal"]
        ),

        Spacer(1, 12)
    ]

    for k, v in data["metrics"].items():
        content.append(
            Paragraph(f"{k}: {v}", styles["Normal"])
        )

    content.append(Spacer(1, 12))

    content.append(
        Paragraph(
            "Optimized Prompt:",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            data["analysis"]["trimmed_prompt"],
            styles["Normal"]
        )
    )

    doc.build(content)

# ---------------- ENDPOINTS ----------------
@app.get("/")
def home():
    return {"status": "TokenScope Active"}

@app.post("/analyze")
async def analyze(
    req: PromptRequest,
    authorization: str = Header(None)
):

    if not authorization or not verify_token(
        authorization.split(" ")[1]
    ):
        return {"error": "Unauthorized"}

    return analyze_prompt_logic(
        req.prompt,
        req.edge_mode
    )

@app.post("/download-report")
async def download_report(
    req: PromptRequest,
    authorization: str = Header(None)
):

    if not authorization or not verify_token(
        authorization.split(" ")[1]
    ):
        return {"error": "Unauthorized"}

    result = analyze_prompt_logic(
        req.prompt,
        True
    )

    payload = {
        "original_prompt": req.prompt,
        "metrics": result["metrics"],
        "analysis": result["analysis"]
    }

    filename = "promptiq_report.pdf"

    generate_pdf(payload, filename)

    return FileResponse(
        filename,
        media_type="application/pdf",
        filename="PromptIQ_Report.pdf"
    )

@app.post("/compare")
async def compare(
    req: CompareRequest,
    authorization: str = Header(None)
):

    if not authorization or not verify_token(
        authorization.split(" ")[1]
    ):
        return {"error": "Unauthorized"}

    res1 = analyze_prompt_logic(req.prompt1, True)

    res2 = analyze_prompt_logic(req.prompt2, True)

    winner = (
        "Prompt 1"
        if res1["metrics"]["total_tokens"] < res2["metrics"]["total_tokens"]
        else "Prompt 2"
    )

    return {
        "prompt1": res1,
        "prompt2": res2,
        "result": {
            "winner": winner
        }
    }

@app.get("/history")
async def get_history(
    authorization: str = Header(None)
):

    if not authorization or not verify_token(
        authorization.split(" ")[1]
    ):
        return {"error": "Unauthorized"}

    return {
        "history": list(reversed(prompt_history))
    }

@app.post("/refine")
async def refine_prompt(req: PromptRequest):

    try:

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "Improve the prompt clarity and specificity"
                },
                {
                    "role": "user",
                    "content": req.prompt
                }
            ]
        )

        return {
            "refined_prompt": response.choices[0].message.content
        }

    except Exception as e:

        return {
            "error": str(e)
        }