# IPO Research Agent

Answers questions about Indian IPO prospectuses, checks every figure and citation against the filing, and shows what changed between a company's draft (DRHP) and final (RHP).

**[Try the live app](https://ai-ipo-research-analyst.vercel.app/)** · [Product case study](docs/PRODUCT.md) · [Engineering notes](docs/ENGINEERING.md)

## Why

A prospectus runs to 500–750 pages, and a second version arrives shortly before the issue opens. Chatbots can read it, but one wrong figure in a research note costs more than the time saved. This project is built around one question: can an analyst rely on the answer without redoing the work?

## What it does

- **Works on any DRHP or RHP you upload.** The PDF is read inside your browser, so there is no file server to pay for and the PDF never leaves your device. A 700-page filing takes about 20 seconds.
- **Checks its own answers.** After the model writes, rule-based code confirms each figure appears in the source cited beside it and each citation points to a real page. Anything that fails is listed above the answer.
- **Keeps the model away from arithmetic.** Headline figures are read from the filing's tables, cross-checked across them, and growth and margins are calculated in Python with the formula shown.
- **Compares draft and final.** New, dropped and re-ranked risk factors, newly reported years and restated figures, with no AI model involved.
- **Says when something isn't there.** Ask for a year the filing doesn't report and it tells you which years it does.

For HDB Financial Services, the comparison shows that the final prospectus opens with a risk that was part of risk 5 in the draft: the promoter may have to cut its stake below 20%.

## Results

Run them yourself with [`evals/run.py`](evals/run.py). Full outputs are in [`evals/results`](evals/results).

| Benchmark | Before | Now |
|---|---|---|
| Growth and margin questions computed correctly | 4 of 12 | **12 of 12** |
| Unreported years answered with an invented "0.00%" | 4 of 4 | **0 of 4** |
| Headline figures matching a reference set read separately from the raw PDF text | – | **48 of 48** |
| Headline figures from 11 new filings (9 companies) | 130 of 189, 10 wrong | **189 of 189**, 0 wrong |
| Headline figures from 10 more new filings (10 companies) | 150 of 199, 4 wrong | **199 of 199**, 0 wrong |
| The same figures, from PDFs read by the upload reader | – | **48 of 48** |
| Full answers correct, including 5 that should be refused | – | **14 of 14** |

| Search method (16 questions, right page found) | Top 5 | Top 10 |
|---|---|---|
| Keyword only | 9 | 13 |
| Semantic only | 14 | 16 |
| Hybrid | 13 | 15 |
| Hybrid + reranker | 13 | 16 |

Semantic search alone does as well as the hybrid here, so the added complexity hasn't yet earned its place on this set.

**Read these with care.** The sets are small and were written with known failures in mind. In the two rows on new filings, "before" is the fair test: it is how the version live at the time did on filings it had never met. "Now" is after fixing what each test exposed, so those filings no longer count as new. Did the first round of fixes carry over? Yes: on the second set, the version before them got 92 of 199 right and the version after got 150.

## How it works

```
question ─► router ─► specialist agent ─► retrieval
                           │
                           ├─► figures and calculations   (Python, from the filing's tables)
                           ├─► draft vs final comparison  (Python)
                           ▼
                     language model writes the answer
                           ▼
                     figures and citations verified  (Python)
```

| | Live demo (Vercel) | Full version (`server.py` or Docker) |
|---|---|---|
| Figures, comparison, verification | Same code: [`api/ipo_core`](api/ipo_core) | Same code |
| Routing | Keywords | LangGraph with a model-based router and specialist agents |
| Search | Keyword (BM25) | Keyword + semantic (ChromaDB) + reranker |
| Upload a prospectus and open it at the cited page | Yes, read in the browser | Yes, same way |
| Add a filing to the semantic index | No | `scripts/ingest_ipo.py` or `POST /api/upload` |

## Deploy

### 1. Deploy Frontend & Serverless API to Vercel

This repository includes a native `vercel.json` and a lightweight serverless handler in [`api/index.py`](api/index.py) designed to run inside Vercel's 250MB serverless limit:

1. Push this repository to your GitHub account.
2. Go to [Vercel Dashboard](https://vercel.com/new) and click **Add New Project** -> **Import Git Repository**.
3. In **Environment Variables**, add:
   * `GROQ_API_KEY`: Your Groq Cloud API key ([console.groq.com/keys](https://console.groq.com/keys))
   * `GROQ_MODEL`: `openai/gpt-oss-120b` or `llama-3.3-70b-versatile`
4. Click **Deploy**. 

*(Optional: To connect the Vercel frontend to a dedicated heavy GPU/CPU container running the full PyTorch + BGE Reranker + ChromaDB pipeline, set the `BACKEND_URL` environment variable in Vercel to your container URL).*

---

### 2. Deploy Container Backend (Render / Railway / Hugging Face Spaces)

A production [`Dockerfile`](Dockerfile) is included for container platforms:

```bash
# Build the container
docker build -t ipo-research-agent .

# Run the container
docker run -p 8000:8000 --env-file .env ipo-research-agent
```

On **Render** or **Railway**:
1. Connect your GitHub repository.
2. Select **Dockerfile** as the build runtime.
3. Add your `GROQ_API_KEY` in the environment settings.
4. Deploy to obtain your public backend URL.

---

## Local Development & Quickstart

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/SunitSinghDhaliwal/ai-ipo-research-analyst.git
cd ai-ipo-research-analyst

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Credentials

Create a `.env` file from the provided example:

```bash
cp .env.example .env
```

Add your Groq API key:

```bash
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
GROQ_ROUTER_MODEL=openai/gpt-oss-120b
GROQ_MAX_TOKENS=2048
```

### 3. Initialize / Build Vector Database

Rebuild or verify the Chroma vector store from the pre-processed filings:

```bash
python scripts/build_vectorstore.py   # resumes if interrupted
```

### 4. Launch Application

```bash
python server.py
```

Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## Tests and benchmarks

```bash
python -m unittest discover tests      # 162 tests; needs the vector index
python evals/run.py figures            # seconds, offline
python evals/run.py unseen --pdfs DIR  # about 1 minute; PDF links are in evals/unseen.json
python evals/run.py calculations       # about 3 minutes, offline
python evals/run.py retrieval          # about 2 minutes, offline
python scripts/serve_lite.py           # the Vercel version on localhost:8001
python evals/run.py answers            # needs the server above and a Groq key
```

The dependency-free tests and the figures benchmark run on every push.

## Limits

- Not investment advice. It reports what filings say and gives no ratings.
- Verification covers figures and citations, not whether the wording around them is right.
- Uploads need a PDF with real text. Scanned filings are refused with an explanation.
- Uploaded filings use keyword search, which found the right page in its top 5 for 9 of 16 questions, against 14 for semantic search.
- The free AI quota is shared by everyone. Each visitor gets 20 questions an hour (`QUESTIONS_PER_HOUR`), counted per server instance, so it slows misuse without fully stopping it. When the quota runs out, calculated figures and matching pages still appear.
- `POST /api/upload` in the full version has no login. Don't expose it publicly.

## License

MIT. See [LICENSE](LICENSE).
