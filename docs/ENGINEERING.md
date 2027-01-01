# Engineering notes

## Design

The language model writes sentences. Code decides the numbers.

```
question ─► router ─► specialist agent ─► retrieval (keyword + semantic + reranker)
                           │
                           ├─► ipo_core.facts    figures read from every table in the filing,
                           │                     cross-checked, then growth and margins in Python
                           ├─► ipo_core.filing_diff   draft vs final, by rules
                           ▼
                     language model writes the answer from that evidence
                           ▼
                     ipo_core.verify   every figure and citation checked against its source
```

`api/ipo_core/` uses only the standard library. The FastAPI server and the Vercel function both import it, and its tests run in CI in seconds with no keys or models. It lives under `api/` because Vercel ships only that folder.

## Uploads for $0

Anyone can add a filing, and the app still runs on a free plan. The obvious design, a server that parses and embeds each PDF, needed 7 to 11 minutes per filing (estimated), a paid host and storage for other people's files. Instead:

1. **The browser reads the PDF.** PyMuPDF runs in a background worker through Pyodide. It runs the same `ipo_core` Python files, which the page downloads from `/api/reader`, so there is one copy of the code.
2. **Table detection only runs where it matters.** Finding tables is slow, so it runs on the 30 to 65 pages that hold a headline metric and several amounts. Borderless tables are rebuilt from the text.
3. **The filing stays in the browser** (IndexedDB). Each question sends the page text and tables as gzip JSON: 1.4 MB for a draft and final of 1,471 pages, against Vercel's 4.5 MB limit.
4. **The server keeps nothing.** It writes the filing to a temporary folder in the same layout as the bundled ones, answers, and deletes it. Every other module works unchanged.

What it costs: the first upload downloads about 25 MB, uploaded filings get keyword search only, and each question resends the filing. I'd revisit this if people uploaded the same filings often enough for a shared index to pay for itself.

The input comes from outside, so the server checks sizes before and after unpacking, accepts only expected fields, and builds its own file names.

## Failures worth knowing about

Each was reproduced on real filings, then fixed with a regression test.

**Semantic search never ran on scoped questions.** Chroma rejects a filter with two conditions unless they are wrapped in `$and`. The code caught the exception and returned an empty list, so "hybrid search" was keyword search for every company. The earlier benchmark missed it because it searched without the filters the app uses. *Lesson: a silent fallback is a hidden outage. It now logs a warning, `/api/health` compares documents with indexed vectors, and a test searches with real filters.*

**A missing year became "0.00% growth".** When FY2026 wasn't reported, the lookup fell back to any year it had, so FY2025 was compared with itself. *Lesson: a fallback that changes the meaning of the question is a bug. Lookups now return nothing, and the answer says what is missing.*

**Years assigned by guesswork.** Tables with unclear headers were assumed to be FY2026. My first replacement was also wrong: PDF extraction puts merged headers one column away from their numbers, which shifted HDB's profit by a year. Comparing against the growth rate printed in the filing caught it. *Lesson: find a check that doesn't share your assumptions.*

**All tests passed throughout.** The 62 tests used tidy tables and a mocked model. None asked a question whose correct answer was "not reported".

## How figures are read

1. Each column is tied to a period printed in the header. Six-month periods get their own label so they never mix with full years.
2. Values are matched to years by order when the counts agree, by nearest column otherwise, and dropped if neither is clear.
3. Tables showing the same year twice (peer comparisons) are skipped.
4. A filing repeats its headline figures in many tables. The most repeated value wins, and a tie is discarded.

## What verification does and doesn't prove

It proves a figure appears in the source cited beside it, allowing for rounding and for million/crore conversion, and that the cited page is real. It doesn't prove the sentence is right. In testing, one answer described a falling margin as an "upward trend" and still passed, because its figures were correct. Another put FY2024 figures in a column headed "DRHP". The evidence given to the model now states the direction of each change and spells out which years are compared, and the interface says what the check covers.

## Known limits

- A full summary makes five model calls and took about 100 seconds locally on Groq's free tier. Single questions took 9 to 20 seconds.
- The benchmark is small, and its questions were written alongside the fixes, with these failures in mind. Treat it as a regression suite, not proof of accuracy on new filings.
- It covers three companies, all reporting in ₹ million. Other units are handled in code and unit tests, but not yet on a full filing.
- Risk factors must be numbered 1, 2, 3 under "SECTION II – RISK FACTORS", which is standard but not guaranteed.
- The hourly question limit lives in each server instance's memory. It slows misuse but doesn't fully stop it.
- `POST /api/upload` in the full version has no login. Keep it private.
- Reading a large PDF needs a few hundred MB of memory, so older phones may fail. They get a message saying so.
