# PromptIQ

**Intelligent token optimization for Large Language Models.** PromptIQ shows which words in a prompt matter, trims low-value ones before the request is sent to the model, and reports the tokens used and saved.

![Home](screenshots/02_Home.png)

## Features

- **Prompt analysis:** token importance heatmap, context window breakdown, token and cost metrics
- **Edge mode:** removes stop words and low-importance words before the LLM call
- **Autocorrect:** fixes spelling and basic grammar in the prompt
- **Intent detection:** TF-IDF + Logistic Regression (76.4% hold-out accuracy on 220 example prompts)
- **Prompt comparison:** words, meaning, total tokens and efficiency
- **Refine:** rewrites a draft prompt to be clearer
- **PDF downloads:** analysis report, LLM response and comparison report
- **Accounts:** JWT authentication, passwords hashed with SHA-256 and bcrypt
- **Extras:** voice input, prompt history, light/dark mode, Chrome extension

## Tech stack

| Layer | Tools |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| LLM | Groq API (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) |
| NLP / ML | scikit-learn, tiktoken, regex |
| Frontend | HTML, CSS, JavaScript |
| Extension | Chrome Manifest V3 |
| Reports | ReportLab |

## How it works

`Prompt → cleaning and autocorrect → intent detection → word scoring → trimming → LLM → metrics and visualization`

## Getting started

You need Python 3.10 or later and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/Abhinav121145/PromptIQ.git
cd PromptIQ/backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Put your own keys in `.env`, then start the backend:

```bash
uvicorn main:app --port 8000
```

In a second terminal, start the frontend:

```bash
cd PromptIQ/frontend
python -m http.server 5500 --bind 127.0.0.1
```

Open http://localhost:5500/login.html and register an account.

### Chrome extension

1. Keep the backend running.
2. Open `chrome://extensions` and turn on **Developer mode**.
3. Choose **Load unpacked** and select the `extension` folder.

## API endpoints

| Method | Endpoint | Purpose | Auth |
|---|---|---|---|
| GET | `/` | Server status | No |
| POST | `/register` | Create an account | No |
| POST | `/login` | Get a token | No |
| POST | `/analyze` | Analyze a prompt | Yes |
| POST | `/compare` | Compare two prompts | Yes |
| POST | `/refine` | Rewrite a prompt | Yes |
| GET | `/history` | Past prompts | Yes |
| POST | `/download-report` | Analysis PDF | Yes |
| POST | `/download-response` | Response PDF | Yes |
| POST | `/download-comparison` | Comparison PDF | Yes |

## Screenshots

| Login | Prompt input |
|---|---|
| ![Login](screenshots/01_Login.png) | ![Input](screenshots/03_Prompt_Input.png) |

| Compare | Light mode |
|---|---|
| ![Compare](screenshots/05_Compare_Input.png) | ![Light](screenshots/08_Light_Mode.png) |

## Limitations

- Token counts use `cl100k_base`, so they are estimates for the Groq models.
- Trimming can change the grammar or nuance of a prompt.
- History is held in memory and users are stored in a local JSON file.
- CORS is open to all origins; this setup is for local use, not production.

## Future work

Database storage, a larger intent dataset, stemming or lemmatization for the classifier, and hosted deployment.
