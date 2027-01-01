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

## What 11 unseen filings broke

Every benchmark passed on the three filings used in development. I then ran the released version on 11 new filings from nine companies: lenders, loss-making technology companies, a state utility, a brewer, a hotel group, pharma and chemicals. It got 130 of 189 headline figures right, left out 49 and got 10 wrong.

| What went wrong | Cause | Fix |
|---|---|---|
| Atomberg's ₹1,489 million loss shown as ₹620 million | The figure came from a subsidiary's table with the same row labels | `statements.py` reads the filing's own statements first. Any table that contradicts them more often than it agrees is ignored |
| A utility's profit before tax four times too high | A pro forma statement was trusted like the real one | Same |
| HDB's net worth shown as ₹158,198 million, not ₹149,365 million | Total equity was treated as net worth. The reference set had the same mistake, so the old benchmark passed | Separate metrics, and a corrected reference |
| "No outstanding litigation" for a company with several cases | Keyword search missed the summary table | Questions about litigation and use of proceeds go to the section itself |
| Three tax cases reported as three criminal cases | The table's cells run together as text | `litigation.py` ties each count to its column, and marks a row unreadable when it can't |
| A quarter's revenue given as the full year, and passed by the checker | The first column is often a part-year | The model gets the full-year figures, and the checker flags part-year ones |

The fixes were written against these filings, so 189 of 189 now is a regression result.

## Then a second set, to check the fixes carried over

I picked ten more companies and wrote the reference from the PDFs before running the app on them.

| Version | Right | Left out | Wrong |
|---|---|---|---|
| Before the first round of fixes | 92 of 199 | 102 | 5 |
| After it, live at the time | **150 of 199** | 45 | 4 |
| After this round | 187 of 199 | 12 | 0 |

So about 75% is the fair figure for a filing the app has never met, and most misses are gaps, not wrong numbers. The mistakes that mattered:

- **A regression from the first round.** Fareye's loss of ₹94 million was given as ₹68 million, its total comprehensive loss. The label wrapped over three lines and the last two looked like "profit for the year". The answer was marked verified, because the figure is in the filing.
- **Pro forma revenue shown as reported.** NLC India Renewables' FY2026 revenue was given as ₹7,298 million, not ₹1,726 million, because a dash in the real row broke its column match.
- **An invented net loss.** Asked for Acko's "net loss", the model subtracted cash taxes from the loss before tax. The app flagged it, but "net loss" wasn't recognised as a question about profit after tax, so the right figure wasn't supplied. Now it is.
- **Row references in labels.** "Net Worth (D=A+B+C)" and "Total Assets (A+B)" weren't recognised, which caused most of the gaps.

The 12 figures still missing came from three filings with unusual tables. A third round filled them with rules that apply to any filing: read the rows from the page text when the table finder returns only a heading, skip only the pro forma columns when reported ones sit beside them, and accept an unnamed "Total (C = A+B)" when the sum checks out. That gives 199 of 199 with none wrong, but these filings were used to write the rules, so it says nothing about how the next new filing will do.

## Checking meaning as well as numbers

Every number in an answer could be in the filing and the answer could still be wrong. Live questions showed four ways:

| What went wrong | What happens now |
|---|---|
| One total for a party's cases printed beside each kind of case | Python writes the litigation table, one row per party. The model only explains the cases |
| "Zero tax cases", under a table listing three | A sentence that denies cases the table lists is flagged |
| A real figure given under the wrong name (another company's net worth, a quarter's profit) | Checked against the full-year figures read from the tables |
| Any of the above reaching the reader | The model gets one more try with the problems listed. The better answer is kept, and its warning stays if it still fails |

The retry only runs when the first answer came back within 25 seconds and doesn't wait for quota, so on a busy day the first answer is shown with its warning.

## What verification does and doesn't prove

It proves a figure appears in the source cited beside it, allowing for rounding and for million/crore conversion, and that the cited page is real. It doesn't prove the sentence is right. In testing, one answer described a falling margin as an "upward trend" and still passed, because its figures were correct. Another put FY2024 figures in a column headed "DRHP". The evidence given to the model now states the direction of each change and spells out which years are compared, and the interface says what the check covers.

## Known limits

- A full summary makes five model calls and took about 100 seconds locally on Groq's free tier. Single questions took 9 to 20 seconds.
- The benchmark is small, and its questions were written alongside the fixes, with these failures in mind. Treat it as a regression suite, not proof of accuracy on new filings.
- It has been tested on filings from 22 companies. One reports in ₹ lakh and the rest in ₹ million. Other units are handled in code and unit tests, but not yet on a full filing.
- Companies with discontinued operations, such as Navi, get no headline profit, because the filing prints no single figure.
- A litigation row whose values can't be tied to columns is marked as unreadable, with a link to the page. None of the 21 test filings has one now.
- The contradiction check covers criminal, tax and regulatory cases, in sentences that say there are none. It won't catch a wrong description of what a case is about.
- Risk factors must be numbered 1, 2, 3 under "SECTION II – RISK FACTORS", which is standard but not guaranteed.
- The hourly question limit lives in each server instance's memory. It slows misuse but doesn't fully stop it.
- `POST /api/upload` in the full version has no login. Keep it private.
- Reading a large PDF needs a few hundred MB of memory, so older phones may fail. They get a message saying so.
