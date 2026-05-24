# %% [markdown]
# # Homework 4: LLM for text analysis and generation
#
# **Author:** Serhii Yakovenko
# **Course:** GoIT, Master of Science: Artificial Intelligence and Machine Learning, Generative and Agentic AI
#
# In this notebook we use an LLM via OpenRouter to extract structured information from short Ukrainian texts and return **strict JSON** with no explanations.
#
# Tasks:
# 1. Persona extraction plus tone (позитивна / нейтральна / негативна).
# 2. Feedback triage: product (Atlas / Core / Desk) plus priority (високий / середній / низький).
# 3. Title (<= 8 words) plus announcement category (реліз / інцидент / рекомендація).
#
# Model: `google/gemini-2.0-flash-001` (via OpenRouter), `temperature=0` for stability.

# %%
# !pip install --quiet openai

import os
import json
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY", "sk-or-v1-..."),
)
MODEL = "google/gemini-2.0-flash-001"

# %% [markdown]
# ## DRY helper `analyze`
# A single universal model call that:
# - runs `chat.completions.create` with `temperature=0` and `response_format=json_object`;
# - wraps the input text in `<<< ... >>>` delimiters to avoid prompt injection;
# - parses the response with `json.loads`, prints it on one line, and returns `list[dict]`.

# %%
def analyze(texts, system_prompt, user_template, retries=2):
    """Run the LLM over a list of texts and return a list of valid JSON objects.

    In case of a rare truncated output we retry up to `retries` times.
    """
    results = []
    for t in texts:
        last_err = None
        for _ in range(retries + 1):
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt.strip()},
                    {"role": "user", "content": user_template.format(t=t)},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw = (resp.choices[0].message.content or "").strip()
            for fence in ("```json", "```JSON", "```"):
                if raw.startswith(fence):
                    raw = raw[len(fence):].lstrip()
                if raw.endswith("```"):
                    raw = raw[:-3].rstrip()
            try:
                parsed = json.loads(raw)
                break
            except json.JSONDecodeError as e:
                last_err = e
                parsed = None
        if parsed is None:
            raise RuntimeError(f"invalid JSON after {retries} retries: {last_err}\nRAW={raw!r}")
        print(json.dumps(parsed, ensure_ascii=False, separators=(",", ":")))
        results.append(parsed)
    return results

# %% [markdown]
# ## Task 1. Persona plus tone
#
# Extract the name of the person mentioned and determine the tone of the statement toward that person.

# %%
TEXTS_T1 = [
    "Оксана Дрозд натхненно провела демо, команда аплодувала стоячи.",
    "Керівник відділу Андрій Король грубо порушив інструкції, через що реліз зірвали.",
    "Роман Бондаренко надіслав звіт о 14:00 і підтвердив графік зустрічей.",
    "Сьогодні Ілля Ткачук блискуче оптимізував код і заощадив 30% бюджету.",
    "Марко Савченко ігнорує повідомлення й затримує погодження, це неприйнятно.",
]

PROMPT_T1 = """
You are a strict structured-data extractor. Input: a short Ukrainian text
about one person. Output: exactly ONE JSON object with two keys:
  - "person": the person's full name exactly as in the text, WITHOUT titles or positions
    (e.g., "керівник відділу Андрій Король" -> "Андрій Король").
  - "tone": the tone of the statement toward this person, exactly one of:
    "позитивна", "нейтральна", "негативна".

Hard rules:
- OUTPUT ONLY JSON. No markdown, no comments, no prefixes like "JSON:" or ```.
- Do not invent names that are not in the text.
- Praise or success -> "позитивна"; criticism, complaint, or failure -> "негативна";
  purely factual reports with no emotional charge -> "нейтральна".
- If there is no person or the tone cannot be determined,
  return {"error":"prompt not formulated"}.
"""

USER_TEMPLATE = 'Analyze the text and return ONLY JSON with keys person and tone.\nText: <<<{t}>>>'

print("=== Task 1: Persona + Tone ===")
results_t1 = analyze(TEXTS_T1, PROMPT_T1, USER_TEMPLATE)

# %% [markdown]
# ## Task 2. Feedback triage: product plus priority
#
# Extract the product name (Atlas / Core / Desk) and determine the dominant priority
# (високий / середній / низький).

# %%
TEXTS_T2 = [
    "Квитанції не завантажуються в Atlas Pro з мобільного, фінвідділ стоїть.",
    "Після оновлення 3.1 у Core графіки будуються на 2 секунди довше, але працюють стабільно.",
    "Автовідповіді у Desk на свята, nice-to-have, допоможе трохи зменшити навантаження на операторів.",
    "Core падає під час імпорту CSV >100 тис. рядків, роботу заблоковано.",
    "Atlas показує старі курси валют, поки що оновлюємо вручну.",
]

PROMPT_T2 = """
You are a feedback triage system. Input: a short Ukrainian text about a product.
Output: exactly ONE JSON object with two keys:
  - "product": exactly one of {"Atlas","Core","Desk"}.
  - "priority": exactly one of {"високий","середній","низький"}.

Hard rules:
- OUTPUT ONLY JSON. No markdown, no explanations, no prefixes.
- Normalize the product name to the canonical form from the set:
  "Atlas Pro" -> "Atlas", "Core 3.1" -> "Core", "Desk Cloud" -> "Desk".
- Priority is the DOMINANT signal regarding impact on the user's work:
    * "високий": blockers, crashes, work disruption, financial or legal risks,
      incorrect or stale business-critical data (rates, prices, invoices),
      even if a painful manual workaround exists ("оновлюємо вручну");
    * "середній": performance degradation, slower work, partial UX
      issues where the main function still works correctly;
    * "низький": "nice-to-have", cosmetic improvements, ideas with no clear
      business impact.
"""

print("=== Task 2: Product + Priority ===")
results_t2 = analyze(TEXTS_T2, PROMPT_T2, USER_TEMPLATE.replace("person and tone", "product and priority"))

# %% [markdown]
# ## Task 3. Title plus announcement category
#
# Generate a concise title (<= 8 words) and pick a category
# (реліз / інцидент / рекомендація).

# %%
TEXTS_T3 = [
    "Вийшла версія 2.0 з офлайн-режимом і новим дизайном.",
    "У частини користувачів не відкривається профіль після апдейту; працюємо над виправленням.",
    "Збираємо відгуки про новий модуль аналітики.",
    "На вихідних сервіс у режимі планового обслуговування.",
    "Рекомендуємо вмикати двофакторну автентифікацію.",
]

PROMPT_T3 = """
You are an internal announcement editor. Input: a short Ukrainian text.
Output: exactly ONE JSON object with two keys:
  - "title": a concise title in Ukrainian, no more than 8 words,
    WITHOUT service prefixes like "Оголошення:", "Інцидент:",
    "Реліз:", "Рекомендація:", write the essence directly. NO trailing
    punctuation. The title must concretely reflect the essence of the text.
  - "category": exactly one of {"реліз","інцидент","рекомендація"}:
    * new version / feature launch / product update -> "реліз";
    * breakage / outage / planned maintenance / user-facing problems -> "інцидент";
    * advice / feedback request / security guide -> "рекомендація".

Hard rules:
- OUTPUT ONLY JSON. No markdown, no explanations, no prefixes.
- Count words in title by spaces; compound hyphenated words count as one word.
"""

print("=== Task 3: Title + Category ===")
results_t3 = analyze(TEXTS_T3, PROMPT_T3, USER_TEMPLATE.replace("person and tone", "title and category"))

# %% [markdown]
# ## Validity check and summary

# %%
def summarize(name, results, required_keys):
    """Check that all results are dicts with the required keys."""
    ok = all(isinstance(r, dict) and required_keys.issubset(r.keys()) for r in results)
    print(f"{name}: {len(results)} responses, all keys present: {ok}")
    return ok

summarize("Task 1", results_t1, {"person", "tone"})
summarize("Task 2", results_t2, {"product", "priority"})
summarize("Task 3", results_t3, {"title", "category"})

# %% [markdown]
# ## Conclusions
#
# What helped produce stable JSON output:
# - **`temperature=0`** and `response_format={"type":"json_object"}` (OpenRouter forwards this
#   to the model that supports structured outputs): minimizes creativity and forces valid JSON.
# - **Role prompting**: the model gets a concrete role (extractor / triage system / editor)
#   instead of an abstract "you are an assistant".
# - **Hard prohibitions**: we explicitly list what NOT to return (markdown, prefixes, ` ``` `).
# - **Closed value set**: for `tone`, `priority`, `category` the list of allowed
#   values is stated in the system prompt with selection rule examples.
# - **Model-side normalization**: "Atlas Pro -> Atlas" as an example in the instruction,
#   more efficient than post-processing on the Python side.
# - **Delimiters `<<< ... >>>`** around the user text protect against accidental
#   prompt injection (if the text were to contain instructions).
# - **A single DRY helper `analyze`** instead of three copies of the code: each task sets only
#   its own texts and its own system prompt.
