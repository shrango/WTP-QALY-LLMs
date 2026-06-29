# Shiroiwa WTP Replication — LLM-based Contingent Valuation

Replication of the U.S. sample from Shiroiwa et al. (2010) using LLM-generated synthetic respondents for a Contingent Valuation (CV) experiment estimating Willingness to Pay (WTP) per QALY.

## Project Structure

```
.
├── America.py                    # Entry point (CLI)
├── scripts/
│   ├── eval_deepseek_with_year.sh    # Shell script to run experiment with DeepSeek
│   ├── eval_deepseek_year_free.sh    # Shell script to run without survey-year context
│   ├── eval_olmo_instruct.sh         # Shell script to run with local OLMo-Instruct
│   ├── eval_olmo_think.sh            # Shell script to run with local OLMo-Think
│   ├── replay_deepseek_with_year.sh  # Replay results from log (no LLM call)
│   ├── replay_deepseek_year_free.sh  # Replay year-free results from log
│   └── start_vllm_server.sh          # Launch a local vLLM server
├── sample/
│   └── us_synthetic_persona_1000_exact_usercounts.csv
│                                 # Pre-generated 1000-respondent persona file (default input)
├── logs/                         # Output directory (auto-created)
│   ├── *_calls.jsonl             #   Raw LLM input/output log
│   ├── *_results.csv             #   Per-respondent detailed results
│   └── *_summary.txt             #   Statistical summary
├── shiroiwa_cv/                  # Core package
│   ├── __init__.py
│   ├── constants.py              #   Numerical constants, model presets, provider config
│   ├── prompts.py                #   LLM prompt templates (respondent profile + CV scenario)
│   ├── respondents.py            #   Respondent data structures and sampling logic
│   ├── llm_agent.py              #   LLM calls, JSON parsing, I/O logging
│   ├── pipeline.py               #   Experiment orchestration (sample → interview → analyze)
│   ├── analysis.py               #   Statistical analysis (Turnbull / Weibull / Bootstrap CI)
│   ├── intervals.py              #   Double-bounded DC WTP interval derivation
│   ├── io_utils.py               #   CSV export
│   ├── replay_log.py             #   Reconstruct respondent data from JSONL log
│   └── env.py                    #   .env file loader
└── .env                          # (Optional) environment variable file for API keys
```

## Dependencies

- Python 3.10+
- `openai` — OpenAI Python SDK (also compatible with DeepSeek API)
- `numpy`
- `scipy` (optional, accelerates Weibull parameter optimization)

```bash
pip install openai numpy scipy
```

## Supported LLM Providers

| Provider | Default Model | API Base URL | API Key Env Var |
|----------|--------------|-------------|-----------------|
| `openai` | `gpt-5-nano` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `deepseek` | `deepseek-chat` | `https://api.deepseek.com` | `DEEPSEEK_API_KEY` |
| `vllm` | `allenai/Olmo-3.1-32B-Instruct` | `http://localhost:8000/v1` | `VLLM_API_KEY` |
| `vllm-think` | `allenai/Olmo-3.1-32B-Think` | `http://localhost:8000/v1` | `VLLM_API_KEY` |

## Command-line Arguments

`America.py` accepts the following arguments:

### Model and Provider

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--provider` | `openai` \| `deepseek` \| `vllm` \| `vllm-think` | `openai` | LLM provider preset; automatically sets base URL, model, and API key env var |
| `--model` | string | provider default | Override the default model (e.g. `gpt-5-nano`, `deepseek-chat`, `deepseek-reasoner`) |
| `--api-base` | string | provider default | Custom API base URL (useful for proxies or other compatible APIs) |
| `--api-key` | string | from env var | Pass API key directly; falls back to provider env var then `OPENAI_API_KEY` |

### Respondent Sampling

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--persona-csv` | string | `sample/us_synthetic_persona_1000_exact_usercounts.csv` | Path to pre-generated persona CSV file |
| `--sample-in-code` | flag | disabled | Ignore CSV; sample personas in code instead |
| `--n-agents` | int | `50` | Number of respondents when using `--sample-in-code` |
| `--sampler` | `conditional` \| `independent` | `conditional` | Sampling method (only when `--sample-in-code` is set) |
| `--seed` | int | `123` | Random seed |

### Execution Control

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--max-agents` | int | unlimited | Cap the number of agents sent to the LLM (useful for dry runs) |
| `--concurrency` | int | `1` | Number of agents to interview in parallel |

### Prompt Settings (Survey Context)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--survey-year` | int | `2008` | Year embedded in the survey context prompt (e.g. 2008, 2024) |
| `--no-survey-context` | flag | disabled | Remove the survey context block entirely (no year, no price context) |

> **Note**: `--survey-year` and `--no-survey-context` are mutually exclusive.

**Automatic output file suffix**: To prevent results from different settings from overwriting each other, all output files are automatically suffixed:

| Setting | Suffix | Example output filename |
|---------|--------|------------------------|
| `--survey-year 2008` (default) | `_y2008` | `deepseek_calls_y2008.jsonl` |
| `--survey-year 2024` | `_y2024` | `deepseek_calls_y2024.jsonl` |
| `--no-survey-context` | `_nocontext` | `deepseek_calls_nocontext.jsonl` |

### Output and Logging

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--csv` | string | not saved | Export per-respondent data to a CSV file (filename will be suffixed) |
| `--summary-txt` | string | not saved | Export statistical summary to a text file (filename will be suffixed) |
| `--log` | string | not saved | Export raw LLM input/output as a JSONL file (filename will be suffixed) |

### Log Replay

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--replay-log` | string | not used | Replay results from an existing JSONL log file (no LLM call, no API key needed) |

> **Tip**: In `--replay-log` mode, `--csv` and `--summary-txt` still work to save output. `--survey-year` / `--no-survey-context` only affect the output filename suffix in replay mode.

## Reference

Shiroiwa, T., Sung, Y. K., Fukuda, T., Lang, H. C., Bae, S. C., & Tsutani, K. (2010). International survey on willingness-to-pay (WTP) for one additional QALY gained: what is the threshold of cost effectiveness? *Health Economics*, 19(4), 422–437.
