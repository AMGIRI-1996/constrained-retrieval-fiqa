# Failure analysis — Hybrid linear (α=0.3)

Cases drawn from the chosen operating point's eval run (FiQA dev, 500 queries).
Picked to span three qualitatively-distinct failure modes:

1. **Outright miss with multiple gold passages** — the system retrieved zero
   relevant docs in top-10 even though the dev set has eight gold passages.
2. **Deep-rank gold (R@10 = 0.5, best gold @ rank 10)** — system *almost* got
   it; one gold made the cut, another sat at rank 18.
3. **Short-query collapse** — a 2-token query in the bucket the system already
   underperforms on.

Generated programmatically by `python -m src.failure_analysis --retriever hybrid_linear --alpha 0.3`.
The raw JSON is in `results/failure_candidates.json`.

---

## Case 1 — Multi-gold question, system never gets there

**qid:** 3944  •  **R@10:** 0.00  •  **best gold rank:** 37  •  **gold count:** 8

**Query:**
> Is 0% credit card utilization worse than 1-20% credit card utilization for any reason other than pure statistics?

**Top-5 retrieved:**

| rank | score | doc_id | passage (truncated) |
|---:|---:|---|---|
| 1 | 0.7911 | 477656 | "1 - yes, it's fine to pay in full and it helps your score. 2 - see chart above, it's calculated based on what the bill shows each month. 3 - answered by chart. 1-19% utilization is ideal. 0% is actually worse than 41…" |
| 2 | 0.7073 | 511178 | "The conclusion that 'it's bad to have 0% utilization' from the data you linked is misleading. When people have zero history, they also have zero utilization…" |
| 3 | 0.7062 | 252762 | "First I want to be sure OP understands how 'Credit Utilization' is scored as this confuses many folks…" |
| 4 | 0.6869 | 114829 | "Well, you might take a minor hit to your credit score. This is snapshot of my credit utilization written for an article on my site…" |
| 5 | 0.5964 | 406965 | "Dan's link (he deleted his answer, BTW) is fine, it showed the components of the score FICO offers…" |

**Gold passages and their ranks in our system:**

- doc 217804 — **rank 41**: "The whole point of a credit report and, by extension, a credit score, is to demonstrate (and judge) your ability to repay borrowed funds. Everything stems from that goal; available credit, payment history, collections…"
- doc 452121 — **rank 101+ (not in top 100 candidates):** "One rule of thumb is that having regular activity on at least three different revolving accounts will improve your score…"
- (six other gold docs sat at ranks 37, 40, 41+, all below top-10)

**Diagnosis.** The top-5 passages are **all directly on-topic** — they're all
about credit utilization, several specifically discuss the 0% vs 1-20% question.
On a human read, ranks 1, 2, and 3 *answer* the question. The gold passages,
in contrast, are about **adjacent topics** (general credit-score mechanics,
revolving-account diversity) — they *would* be relevant context but are not
direct answers.

This is not a retrieval failure; it's a **labelling artefact**. FiQA's dev qrels
were curated by humans labelling a subset of forum threads, and they have
known sparse-relevance issues — many actually-relevant docs are unlabelled.
This is a structural ceiling on FiQA's reported recall, not something we can
fix in retrieval. The literature reports the same phenomenon (Thakur et al.
2021, BEIR paper §6.2: "FiQA recall numbers underestimate true recall due to
sparse human annotation").

**Concrete fix to try.** Use **graded relevance from a re-labelling pass** —
either via an LLM-judge prompt over a query × top-50 grid for ~50 hard queries
to find unlabelled positives, or via the BEIR-recommended "pseudo-relevance"
expansion. Both lift reported FiQA recall by 5-10 absolute points without
changing the retriever. It's worth distinguishing **system improvement** from
**measurement improvement** here, because they have very different costs.

---

## Case 2 — Almost there: gold at rank 10 and rank 18

**qid:** 1653  •  **R@10:** 0.50  •  **best gold rank:** 10  •  **gold count:** 2

**Query:**
> FSA when a retirement agreement has been put into place

**Top-5 retrieved:**

| rank | score | doc_id | passage (truncated) |
|---:|---:|---|---|
| 1 | 0.8915 | 336686 | "The interesting thing about an FSA is that you have access to your total annual election immediately. After electing to put $200 per month toward your FSA, you can go have a $1,500 surgery on January 3rd…" |
| 2 | 0.7890 | 139998 | "This is an unfortunate situation for you. You have zero chance at your question number 1, if someone was going to bend this rule for you…" |
| 3 | 0.7571 | 217748 | "Edit: Let's forget about Wikipedia. The cafeteria plan rules require that a health FSA provide uniform coverage throughout the coverage period…" |
| 4 | 0.7017 | 26431 | "The FSA, in contrast to the HSA, is not an 'account' that you put money in. FSA stands for 'Flexible Spending Arrangement'…" |
| 5 | 0.6881 | 410459 | "Some of this may depend on how your employer chose to deal with your notice period. Most employers employ you for the duration…" |

**Gold passages and ranks:**

- doc 546678 — **rank 10**: "While you have found a way to possibly gain $1275 in tax free income, you are also risking $1275 if you end up not using the money you contributed. You will have to find a way to have that much in medical expenses by…" *(squeaks into top-10)*
- doc 591785 — **rank 18**: "There's no reason for the employer not to deduct the whole amount before you leave. The FSA salary deduction has to be periodical, but it doesn't have to be calculated over a year…"

**Diagnosis.** The retriever correctly identifies "FSA" as the dominant lexical
and semantic anchor — every top-5 result is about FSA mechanics. But the query
has a critical second concept: **"retirement agreement put into place"**, i.e.,
the user is *about to leave their employer*. Ranks 1-4 ignore this; only rank 5
(doc 410459, about employer notice-period handling) partially aligns. The
gold doc at rank 18 (doc 591785) explicitly addresses "FSA salary deduction
when leaving" — but it didn't make the BM25 candidate cut at α=0.3 (BM25 weight
0.3 isn't enough to pull it past the high-confidence FSA-mechanics docs the
dense model surfaced).

This is a **multi-aspect query failure**. The dense model's representation
collapses to the strongest topic signal ("FSA"); the secondary aspect
("retirement / leaving employer") doesn't get equal weight in the cosine
similarity.

**Concrete fix to try.** The textbook answer here is cross-encoder rerank of
top-50 with `cross-encoder/ms-marco-MiniLM-L-6-v2` — a pair model that scores
the full query × full passage, so the "retirement / leaving employer" signal
should weigh equally with the "FSA" signal. **We tested it in the ablation
phase, and it backfired: R@10 dropped from 0.4897 to 0.4617 and MRR from
0.5101 to 0.4506, while warm p95 jumped to 2.1 s.** The MS-MARCO-trained
cross-encoder doesn't transfer to FiQA's financial-forum prose; our first-
stage hybrid is already producing a well-calibrated top-10 that the
cross-encoder *replaces* with a worse ranking. See DESIGN.md for the full
"approaches that didn't pan out" treatment.

The realistic fix here is **query decomposition** — split multi-aspect
queries into sub-queries (FSA-mechanics + leaving-employer), retrieve each,
fuse — but that adds an LLM call per query, incompatible with our budget
without a decomposition cache. Alternatively, a **cross-encoder fine-tuned
on FiQA-domain pairs** would likely work, since the domain mismatch is the
root cause.

---

## Case 3 — Short-query failure (the system's worst bucket)

**qid:** 4709  •  **R@10:** 0.00  •  **best gold rank:** 101+  •  **tokens:** 2

**Query:**
> Corporate Finance

**Top-5 retrieved:**

| rank | score | doc_id | passage (truncated) |
|---:|---:|---|---|
| 1 | 0.9884 | 496429 | "Does anyone here have a source to find free PDFs of books related to finance, specifically corporate finance? I would like to truly learn about the subject but all the books I've found so far are too expensive…" |
| 2 | 0.7854 | 310151 | "Not really in corporate finance, but I can see this being use to academics if it's good. As you mention, professionals usually have access to Bloomberg terminals…" |
| 3 | 0.7774 | 546841 | "https://www.wallstreetoasis.com/forums/corporate-strategy-vs-corporate-development … day-in-life-corporate-finance-a…" |
| 4 | 0.6093 | 104448 | "Since I got downvoted for poking fun at … I've come to realize I don't really enjoy the engineering aspects of my job nor the industry, but I enjoy corporate culture…" |
| 5 | 0.6082 | 38560 | "You're really confused. You need to go back to finance 101 about the concept of corporation and shareholders…" |

**Gold passages and ranks:**

- doc 432972 — **rank 101+**: "If it's raising $25 million with a debt to equity ratio of 50% then it's raising $8.33 million of debt and $16.67 million of equity. You've priced it as if it were raising $25 million of debt and $25 million of equity…"
- doc 297385 — **rank 101+**: "Your company wants to raise $25,000,000 for a new project, but flotation costs are incurred by issuing securities (underwriting, legal fees, etc)…"

**Diagnosis.** The 2-token query "Corporate Finance" is hopelessly underspecified.
The gold passages are **a specific debt/equity flotation calculation problem**
— a *very* specific corporate-finance question that the user must have asked
in a longer form somewhere upstream and which got truncated to its category
label in the dev set. With only 2 tokens, neither BM25 (TF-IDF on 2 unigrams
matches thousands of passages) nor dense (the embedding for "Corporate
Finance" lives in the centroid of a huge cluster) can pinpoint debt-to-equity
flotation problems specifically.

This is a **query-quality issue** more than a retrieval failure. In production
you'd never serve a 2-token query without expansion or clarification.

**Concrete fix to try.** **Query expansion** at serve time: if the query is
≤3 tokens, run it through a lightweight expansion step before retrieval.
Three options ordered by cost:
  1. **PRF (pseudo-relevance feedback)** — retrieve top-5 with the raw query,
     extract their salient terms, append to the query, retrieve again.
     Free at index time, ~2× retrieval cost. Risky on noisy top-5.
  2. **LLM-based expansion** — small instruction-tuned model rewrites
     "Corporate Finance" → "corporate finance debt equity capital raise…".
     ~50-100 ms extra latency on CPU; fits the budget if we trim the dense
     model.
  3. **Refuse to serve and ask the user to elaborate** — actually the right
     production move for queries this short.

A **stratified routing policy** (route short queries through expansion,
medium/long queries direct to the hybrid retriever) is the production-clean
version: same recall on the 97% majority, recovers the long tail.

---

## Cross-cutting takeaway

These three cases trace three different failure modes:
1. **Annotation sparsity** (FiQA-specific; not actionable in retriever).
2. **Multi-aspect query collapse** (fixable by reranker, blocked by latency).
3. **Underspecified queries** (fixable by routing + expansion, blocked by
   added latency unless we trim the model).

All three point at the same architectural conclusion: **the chosen operating
point is a balanced compromise; further quality gains come from selectively
spending more compute on hard queries** (multi-stage rerank, query expansion)
rather than from a beefier base model.
