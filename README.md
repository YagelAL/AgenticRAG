# AgenticRAG

Question answering over the Apache Kafka Jira tracker (Jira project KAFKA, 11,612 fixed tickets). You ask a question, the system finds the most relevant tickets, and Qwen2.5-7B writes an answer that cites ticket keys such as KAFKA-12345.

## Architecture

```
Jira REST API --ingest.py--> data/tickets.json --index.py--> chunks (36,217)
                                                   |-- bge-small-en-v1.5 embeddings -> Qdrant (local file)
                                                   '-- BM25 (pickle)
retrieve.py: dense top-50 + BM25 top-50 -> RRF (k=60) -> one chunk per ticket -> top-k

agent.py (LangGraph):
  START -> route -+-> lookup (ticket key in question) -----------+
                  '-> retrieve -> grade -(enough)----------------+-> generate -> END
                                    '-(not enough, loops < 2)-> rewrite -> retrieve

LLM: Qwen2.5-7B-Instruct on vLLM (SLURM GPU) <- SSH tunnel <- localhost:8000
UI: Streamlit (app.py).  Eval: eval.py (build, retrieval, agent).
```

If the LLM server is down, the agent returns a retrieval-only answer, the trace shows "llm down: <ErrorType>" and the UI shows a red badge. The answer marks any cited key that is not in the retrieved context as "(not in sources)".

## Quickstart

```bash
conda create -n agenticrag python=3.12 -y && conda activate agenticrag
pip install -r requirements.txt
cp .env.example .env        # set LLM_API_KEY to the contents of ~/.agenticrag_vllm_key

cd src
python ingest.py            # Jira -> data/raw, data/tickets.json (deletes stale chunks.json)
python index.py             # run after every ingest: chunks, embeddings, Qdrant, BM25 (about 185 s on MPS)
python agent.py "Why does the consumer rebalance repeatedly?" [--component streams]
streamlit run app.py        # http://localhost:8501
```

The agent needs the vLLM server. The cluster steps (sbatch, tunnel, scancel) are in [RUNBOOK.md](RUNBOOK.md).

## Eval

```bash
cd src
python eval.py --mode build [--n 100]     # needs LLM, writes data/eval/questions.jsonl
python eval.py --mode retrieval [--file ../data/eval/human.jsonl]
python eval.py --mode agent [--file ../data/eval/human.jsonl]   # needs LLM
```

Stop Streamlit before eval or pytest. The local Qdrant index allows one process at a time. The 12 tests run from the repo root: `python -m pytest -q tests`. The retrieval eval strips KAFKA keys from queries and skips empty ones.

## Results

Corpus: 11,612 tickets, 36,217 chunks (180-word windows, token split above 500). Comments kept 34,427, dropped 11,536 (bot or too short). Metrics use percentile bootstrap 95% CI, 10,000 resamples.

Build (round 2): 100 questions kept, 121 candidates dropped as leaky or empty (a KAFKA key, an identifier from the ticket, or query-coverage overlap above 0.8 with the ticket). Mean question-ticket overlap (query coverage, content words) is 0.57.

Retrieval, LLM-generated questions, n=100:

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR |
|-----------|-----|-----|-----|------|-----|
| dense | .610 [.510,.710] | .730 [.640,.810] | .770 [.680,.850] | .840 [.760,.910] | .682 [.600,.762] |
| BM25 | .690 [.600,.780] | .750 [.660,.830] | .770 [.690,.850] | .820 [.740,.890] | .729 [.647,.810] |
| hybrid | .690 [.600,.780] | .750 [.670,.830] | .830 [.750,.900] | .880 [.810,.940] | .746 [.667,.820] |

Paired differences (n=100): hybrid minus dense R@5 +.060 [-.020,.140], MRR +.064 [.007,.122]. Hybrid minus BM25 R@5 +.060 [.000,.120], MRR +.017 [-.033,.066].

Retrieval, hand-written questions, n=15:

| Retriever | R@5 | R@10 | MRR |
|-----------|-----|------|-----|
| dense | .800 [.600,1.0] | .800 [.600,1.0] | .574 [.363,.783] |
| BM25 | .800 [.600,1.0] | .867 [.667,1.0] | .682 [.473,.876] |
| hybrid | .933 [.800,1.0] | 1.000 | .717 [.534,.893] |

Agent (Qwen2.5-7B-Instruct, vLLM 0.31.0, one A100 GPU; latency depends on the GPU, an RTX A5000 gave about 7.5 s):

| Set | n | citation_hit | citation_precision | has_citation | avg_loops | latency (s) |
|-----|---|--------------|--------------------|--------------|-----------|-------------|
| LLM-generated | 100 | .790 [.710,.870] | .656 [.577,.733] (n=98) | .980 [.950,1.0] | .620 [.460,.780] | 3.90 [3.66,4.15] |
| hand-written | 15 | .867 [.667,1.0] | .656 [.467,.833] | 1.0 | .667 [.267,1.133] | 3.97 [3.20,4.89] |

LLM-generated set: n_scored 100, excluded_llm_down 0.

## Caveats

- Questions were written by an LLM from ticket text. Even after the leakage filter this favors BM25 (lexical overlap).
- One gold key per question undercounts near-duplicate tickets that are also valid answers.
- The hand-written slice has n=15, so its intervals are wide.
- The eval questions have not been hand-reviewed.
- If the rewrite returns the same query, the agent makes one last search without the component filter and then answers.
- Qdrant local mode warns above 20k points. It still works.

## Layout

```
src/        config, ingest, index, retrieve, agent, render, app, eval
tests/      test_eval.py, test_graph.py, test_render.py, test_search.py (12 tests)
scripts/    serve_vllm.sbatch, tunnel.sh
data/       raw/, index/, eval/, tickets.json, chunks.json (gitignored)
RUNBOOK.md  step-by-step run guide
```
