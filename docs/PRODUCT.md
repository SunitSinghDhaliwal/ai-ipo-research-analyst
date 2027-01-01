# Product case study

## The problem

An Indian IPO prospectus runs to 500–750 pages. A company files a draft (DRHP), then a final version (RHP) shortly before the issue opens. An analyst who read the draft must work out what changed, in days, across two documents that don't mark their edits.

General chatbots help with reading but create a second problem: one wrong figure in a research note costs more than the time saved. So the product question is less "can it answer?" than **"can an analyst rely on the answer without redoing the work?"**

## Who it is for

| User | Job to be done | What they need most |
|---|---|---|
| Junior equity research analyst (primary) | Draft an IPO note before the issue opens | Figures with page references they can defend |
| Retail investor who reads filings (secondary) | Decide whether an IPO deserves a closer look | Plain-language risks, no advice |

*Status: assumptions from studying the filings, not from user interviews. See "What I would test next".*

## Product decisions

**1. Refuse instead of guess.** Asked for a year the filing doesn't cover, the app says so and lists the years it does. An earlier version answered "0.00% growth, remained flat". That is the worst kind of failure, because nothing about it looks wrong.

**2. Show the check, not a confidence score.** Each answer reports how many figures and citations were confirmed against the filing, and names any that weren't. A model's "95% confident" gives the analyst nothing to act on. "This figure isn't in the cited source" does.

**3. Lead with what changed.** The Draft vs Final report came from asking where the time goes on RHP day. For HDB Financial Services it shows:
- Risk factors went from 78 to 85.
- The final's **first** risk is that the promoter may have to cut its stake below 20% under a draft RBI circular. In the draft this was part of risk 5.
- FY2025 revenue rose 15.02% while profit after tax fell 11.58%.
- None of the 20 headline figures reported in both filings was restated.

**4. No buy or sell calls.** The app reports what the filing says. Advice would need regulatory registration and would undermine the trust the rest of the product is built on.

## How I would measure it

| | Metric | Why |
|---|---|---|
| North star | Answers used without re-checking, per analyst per week | Captures trust and usefulness together |
| Quality | Share of figures confirmed against the cited source | Already measured on every answer |
| Guardrail | Wrong figures shown as verified | Target is zero; one is a release blocker |
| Guardrail | Refusals on questions the filing does answer | Stops the product becoming safe but useless |
| Speed | Time from RHP release to a finished change review | The customer's own measure of value |

## Trade-offs

- **Coverage for correctness.** When a table's year is ambiguous, the figure is dropped. The app will sometimes say "not found" when a person could work it out.
- **Explainable for clever.** Risk factors are paired by wording similarity, not a language model. It's instant, free and repeatable, but a heavily rewritten risk can look new. The report says so.
- **Private and free over fast search.** Uploads are read on the visitor's device and never stored. That keeps running costs at zero and removes a trust barrier, but uploaded filings get simpler search than the full version.
- **Two deployments.** The public demo leaves out the large search models to fit a serverless limit. Both versions share the code that handles figures and verification, so the numbers agree.

## What I would test next

1. **Watch five analysts compare a DRHP and an RHP by hand.** Riskiest assumption: that finding changes is the slow part, not writing about them.
2. **Put a wrong figure in a test answer.** Does the warning get noticed? If not, the panel is decoration.
3. **Measure refusal tolerance.** How many "not found" replies before someone stops using it?

## Roadmap

| Next | Later | Not planned |
|---|---|---|
| Customer concentration and promoter-sale flags | Side-by-side company comparison | Price or listing-gain predictions |
| Export the change report to Word | Alerts when a tracked company files its RHP | Buy or sell ratings |
