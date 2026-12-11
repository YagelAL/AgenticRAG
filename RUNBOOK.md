# AgenticRAG Runbook

## 1. What this is

AgenticRAG answers questions about the Apache Kafka bug tracker (Jira project KAFKA). You ask something like "Why does the consumer rebalance loop forever?". The system finds the few tickets most likely to hold the answer. This is the retrieval part of RAG (Retrieval-Augmented Generation). Then Qwen2.5-7B reads only those tickets and writes an answer with ticket keys like KAFKA-12345.

It is agentic because a small decision graph wraps the model. It routes the question, grades the retrieved tickets, rewrites the query and retries if they are weak, and then writes the answer. The model runs on the university SLURM cluster. Your Mac reaches it through an SSH tunnel.

Final decisions: all 11,612 tickets, local Qdrant, eval n=100 plus 15 hand-written questions, smoke tests in `tests/`, public GPU pool first with owner node compute-0-102 as fallback.

## 2. Parts

| File | What it does |
|------|--------------|
| `src/config.py` | Paths, constants, `.env` loading |
| `src/ingest.py` | Fetches tickets from Jira, caches pages in `data/raw/`, cleans text, drops bot comments, writes `data/tickets.json`, deletes stale `data/chunks.json` |
| `src/render.py` | Formats the answer, citations and trace for the CLI and UI |
| `src/index.py` | Builds chunks (`data/chunks.json`), embeds them, fills Qdrant (`data/index/qdrant/`), pickles BM25 |
| `src/retrieve.py` | `search(query, k, component)`: dense plus BM25, merged with RRF |
| `src/agent.py` | LLM client and the LangGraph agent. Also a CLI |
| `src/app.py` | Streamlit chat page |
| `src/eval.py` | `--mode build`, `retrieval`, `agent` |
| `scripts/serve_vllm.sbatch` | SLURM job that starts vLLM |
| `scripts/tunnel.sh` | Opens the SSH tunnel to `localhost:8000` |
| `tests/` | 25 tests in 5 files: eval helpers, agent graph with a stub LLM, render, search, prompt injection |
| `src/redteam.py` | Live prompt injection attacks against vLLM. Run after changing the model or a prompt |
| `.env.example` | `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` |

## 3. Glossary

| Term | Plain meaning |
|------|---------------|
| Chunk | A piece of a ticket (180-word window, 40 overlap). The unit that gets searched. |
| Embedding | 384 numbers from the bge-small model. Similar meaning gives similar numbers. |
| BM25 | Keyword scoring. Good for exact tokens like `KAFKA-12345`. |
| RRF | Reciprocal Rank Fusion. Merges two ranked lists by rank, score = sum of 1/(60+rank). |
| Hybrid | Dense plus BM25 merged with RRF, one result per ticket. |
| Agent graph | route, lookup, retrieve, grade, rewrite, generate. Each node updates shared state. |
| vLLM | Inference server with an OpenAI-style API. |
| SSH tunnel | `ssh -N -L`. Makes the cluster node's port appear on your localhost. |
| recall@k | Share of questions with a gold ticket in the top k. |
| MRR | Mean of 1/rank of the first gold ticket. |
| Bootstrap CI | Resample questions with replacement 10,000 times, take the 2.5th and 97.5th percentiles. Always read it with n. |

## 4. Real numbers (verified 2026-11-30)

| Item | Value |
|------|-------|
| Tickets | 11,612 |
| Chunks | 36,217 |
| Comments kept / dropped | 34,427 / 11,536 (bot or short) |
| Index build | about 185 s on MPS |
| Eval build (round 2) | 100 kept, 121 dropped as leaky or empty, mean question-ticket overlap 0.57 |
| Retrieval, LLM set n=100, hybrid | R@5 .830 [.750,.900], R@10 .880 [.810,.940], MRR .746 [.667,.820] |
| Retrieval, human set n=15, hybrid | R@5 .933 [.800,1.0], MRR .717 [.534,.893] |
| Agent, LLM set n=100 | citation_hit .790 [.710,.870], precision .656 [.577,.733] (n=98), latency 3.90 s (A100) |
| Agent, human set n=15 | citation_hit .867 [.667,1.0], precision .656 [.467,.833], latency 3.97 s (A100) |

Full tables with all retrievers and paired differences are in `README.md`.

## 5. Runbook

M = Mac, C = cluster. Connect to the university VPN before any `ssh` or `rsync`. Python commands run from `src/`. The pytest command runs from the repo root.

### Step 1. Environment (M)

```bash
cd ~/Desktop/Projects/AgenticRAG
conda create -n agenticrag python=3.12 -y && conda activate agenticrag
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `LLM_API_KEY` to the contents of `~/.agenticrag_vllm_key`.
Pass: `python --version` prints 3.12.x and `pip install` ends without errors.

### Step 2. Ingest tickets (M)

```bash
cd src
python ingest.py
```

It pulls all 11,612 tickets in about 12 requests and caches pages in `data/raw/`. A re-run skips cached pages. It deletes the stale `data/chunks.json`, so run `index.py` after every ingest. After pulling the prompt injection changes, rerun `ingest.py` and `index.py` once: cached pages are reused, and the rebuilt data has no invisible characters.
Pass: the log ends with `tickets=11612 manifest_total=11612` and a `comments kept=34427 dropped(bot/short)=11536` line. `data/tickets.json` exists.

### Step 3. Build the index (M)

```bash
python index.py
```

Pass: the log shows `chunks=36217 qdrant_count=36217`. It takes about 185 s on MPS. A warning about Qdrant local mode above 20k points is expected.

### Step 4. Search smoke test (M)

```bash
cd ..
python -m pytest -q tests
```

Pass: all tests pass. Stop Streamlit first.

### Step 5. Start the LLM server (C)

Do this early, the queue can be long. The key file is `~/.agenticrag_vllm_key` on the Mac.

```bash
ssh yagelalfasi@powerslurm-login3.tau.ac.il "mkdir -p /noamk102/user/yagelalfasi/AgenticRAG/logs"
scp ~/.agenticrag_vllm_key yagelalfasi@powerslurm-login3.tau.ac.il:/noamk102/user/yagelalfasi/AgenticRAG/.vllm_key
rsync -av scripts/ yagelalfasi@powerslurm-login3.tau.ac.il:/noamk102/user/yagelalfasi/AgenticRAG/scripts
ssh yagelalfasi@powerslurm-login3.tau.ac.il
cd /noamk102/user/yagelalfasi/AgenticRAG
chmod 600 .vllm_key
sbatch scripts/serve_vllm.sbatch
```

The job (`kafka_vllm_qwen7b`) uses the public pool: `gpu-general-pool`, account `noamk-users_v2`, qos `public`, excludes compute-0-102, 0-376 and 0-300, 1 GPU, 32 GB RAM, 12 h limit. It aborts if the GPU has under 24 GB or if `.vllm_key` is missing. Owner fallback: edit the `#SBATCH` lines to `--partition=gpu-noamk-pool --account=noamk102 --qos=owner --nodelist=compute-0-102 --mem=24G` (GPUs 0, 2 and 7 on that node are broken).

Check the queue and the log:

```bash
squeue -u yagelalfasi -o "%.10i %30j %10T %R"
tail -f logs/vllm_<jobid>.out
```

Pass: the job is RUNNING and the log contains `Application startup complete`. Never run vLLM on the login node.

### Step 6. Open the tunnel (M)

In a new terminal on the Mac:

```bash
cd ~/Desktop/Projects/AgenticRAG
bash scripts/tunnel.sh
```

It exits if the job is not RUNNING. Otherwise it forwards `127.0.0.1:8000` to the node and stays open. Leave it running. Wait a few seconds before the next step.

### Step 7. Test the endpoint (M)

```bash
curl -H "Authorization: Bearer $(cat ~/.agenticrag_vllm_key)" http://127.0.0.1:8000/v1/models
```

Pass: JSON that lists `Qwen/Qwen2.5-7B-Instruct`.

### Step 8. Ask the agent (M)

```bash
cd src
python agent.py "Why does the consumer rebalance repeatedly?" --component streams
python agent.py "What is KAFKA-12345 about?"
```

Pass: an answer, `citations:` with KAFKA keys, a `trace:` line and `llm_down: False`. Keys that are not in the retrieved context are marked "(not in sources)". If the LLM is down the trace shows "llm down: <ErrorType>". A question with a ticket key should go route, lookup, generate. `--component` is optional.

### Step 9. Build the eval set (M, needs LLM)

```bash
python eval.py --mode build --n 100
```

This writes `data/eval/questions.jsonl` and overwrites it if it exists. The hand-written 15 questions live in `data/eval/human.jsonl`, build does not touch them.
Pass: the last line reads `wrote 100/100 questions ... mean question-ticket overlap 0.xx`. Candidates with a KAFKA key, an identifier from the ticket, or query-coverage overlap above 0.8 with the ticket are dropped, as are empty ones.

### Step 10. Retrieval eval (M, no LLM)

```bash
python eval.py --mode retrieval
python eval.py --mode retrieval --file ../data/eval/human.jsonl
```

Pass: a table of recall@k and MRR for dense, bm25 and hybrid with 95% CI and n, plus paired hybrid differences. KAFKA keys are stripped from queries and empty queries are skipped. Stop Streamlit first.

### Step 11. Agent eval (M, needs LLM and tunnel)

```bash
python eval.py --mode agent
python eval.py --mode agent --file ../data/eval/human.jsonl
```

Pass: lines for citation_hit, citation_precision, has_citation, avg_loops and latency, each with CI and n. Questions answered while the LLM was down are excluded and counted as `excluded_llm_down`. Expect about 8 s per question.

### Step 12. Run the UI (M)

```bash
streamlit run app.py
```

Pass: the page opens at http://localhost:8501 with a green LLM badge. The sidebar has a Component selector and a Top-k slider (3 to 10). Offline test: stop `tunnel.sh`, ask a question, expect a retrieval-only answer and a red badge.

### Step 13. Stop the cluster job (C)

```bash
ssh yagelalfasi@powerslurm-login3.tau.ac.il "scancel -u yagelalfasi -n kafka_vllm_qwen7b"
```

Pass: `squeue -u yagelalfasi` shows no `kafka_vllm_qwen7b`. Do this every time, the job holds a GPU for up to 12 hours. Then close the tunnel terminal.

## 6. Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `ssh` or `rsync` times out on port 22 | VPN is off. Connect to the university VPN. |
| `curl` says connection refused right after `tunnel.sh` | The tunnel needs a few seconds. Wait and retry. |
| `curl` returns 401 | No or wrong key. Send `Authorization: Bearer $(cat ~/.agenticrag_vllm_key)`. Make sure `.env` has the same value and the server got the same key in `.vllm_key`. |
| `tunnel.sh` prints `vLLM job not running` | Job is PENDING or gone. Check `squeue`. Wait for RUNNING and `Application startup complete`. |
| Job log says `missing .../.vllm_key` | Copy the key file to the cluster and run `chmod 600`, then resubmit. |
| Job log says `GPU has ... < 24GB` | Landed on a small GPU. Resubmit or use the owner fallback. |
| Qdrant lock error ("already accessed by another instance") | Another process has the index. Stop Streamlit, or any other `agent.py`, `eval.py` or pytest run. |
| Agent answer says retrieval only, red badge | LLM is down. Check the tunnel and the job. |
| Port 8000 already in use | An old tunnel is running. Find it with `lsof -i :8000` and stop it. |
| Ingest gets HTTP 429 or 5xx | The script retries with backoff. If it still fails, wait and re-run. It resumes from the cache. |
| Eval build drops many questions | Expected. The leakage filter removes questions with a KAFKA key, an identifier from the ticket, or high overlap with the ticket, and empty ones. 121 candidates were dropped for the n=100 set. |

## 7. Safety and cost

- Never run GPU work on the login node. Use `sbatch`.
- The vLLM server is reachable by other cluster users. It uses a random port and an API key. Do not print or paste the key.
- `/noamk102` quota is about 250 GB. Qwen weights are about 15 GB in `HF_HOME=/noamk102/user/yagelalfasi/scratch/hf`.
- The job uses the shared read-only env `phishing_env_cu129`. Do not install packages into it.
- Always `scancel` when done.

## 8. Caveats on the results

- Questions were LLM-generated from ticket text. Even after filtering this favors BM25.
- One gold key per question undercounts near-duplicate tickets.
- The n=15 human slice has wide CIs.
- Eval questions have not been hand-reviewed.
- If the rewrite returns the same query, the agent makes one last search without the component filter and then answers.
