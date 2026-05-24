# GoIT - LLM Homework 04

Homework for the GoIT course *Master of Science: AI and ML, Generative and Agentic AI*, Topic 4: **LLM for text analysis and generation**.

The solution contains 3 tasks that use an LLM via OpenRouter to extract structured information from short Ukrainian texts with strict JSON output:

1. **Persona + Tone**: extract the person's name and detect the tone of the statement (`позитивна / нейтральна / негативна`).
2. **Product + Priority**: feedback triage with product (`Atlas / Core / Desk`) and priority (`високий / середній / низький`).
3. **Title + Category**: generate a concise title (<= 8 words) and pick a category (`реліз / інцидент / рекомендація`).

## Stack

- Python 3.11+
- `openai` SDK (with `base_url=https://openrouter.ai/api/v1`)
- Model: `google/gemini-2.0-flash-001`
- `jupytext` for `.py` and `.ipynb` conversion

## How to run

```bash
pip install openai jupytext jupyter

# Convert .py to .ipynb (optional, if .ipynb already exists)
jupytext --to notebook dz_topic_04_Serhii_Yakovenko.py

# Execute all cells
export OPENROUTER_API_KEY=sk-or-v1-...
jupyter nbconvert --to notebook --execute dz_topic_04_Serhii_Yakovenko.ipynb \
  --output dz_topic_04_Serhii_Yakovenko.ipynb

# Or interactively
jupyter notebook dz_topic_04_Serhii_Yakovenko.ipynb
```

## Files

- `dz_topic_04_Serhii_Yakovenko.ipynb`: final notebook with executed cells.
- `dz_topic_04_Serhii_Yakovenko.py`: source script in jupytext format (with `# %%` cell markers).

## Prompting techniques

- `temperature=0` plus `response_format={"type":"json_object"}` for stable JSON.
- Role prompting: the model gets a concrete role ("extractor", "triage system", "editor").
- Closed value sets stated directly in the system prompt with selection rule examples.
- Model-side normalization: `Atlas Pro -> Atlas`, `Core 3.1 -> Core`.
- Delimiters `<<< ... >>>` around user text to protect against accidental prompt injection.
- A single DRY helper `analyze(texts, system_prompt, user_template)` with retry on JSON decode errors.

## Author

Serhii Yakovenko
