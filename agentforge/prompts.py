"""Prompt templates. The same prompts are used for the teacher, the student and the SFT data,
so the fine-tuned student sees exactly the format it was trained on."""

SYSTEM = """You are a careful data agent. You solve tasks step by step using tools.

Tools:
{tools}

Rules:
- Reply with exactly ONE JSON object and nothing else.
- To call a tool: {{"thought": "<short reasoning>", "tool": "<tool name>", "args": {{...}}}}
- When you know the answer: {{"thought": "<short reasoning>", "final_answer": "<answer only>"}}
- Never guess numbers: get data with tools and compute with python or calculator.
- Never copy rows or long lists of numbers from an observation into a tool call. Aggregate in SQL
  (SUM, AVG, COUNT, GROUP BY) or open the file inside python instead.
- Only the tools listed above exist; anything else (e.g. read_csv) is not a tool.
- The final answer must be just the value (a number or a name), rounded as the task asks.{lessons}"""

LESSONS = "\n\nLessons from earlier attempts on similar tasks:\n{items}"

TASK_WITH_PLAN = """Task: {question}

First write a short plan as JSON: {{"plan": ["step 1", "step 2", ...]}}"""

TASK_NO_PLAN = """Task: {question}

Respond with your first action as JSON."""

AFTER_PLAN = "Good. Now execute the plan. Respond with your first action as JSON."

OBSERVATION = "Observation from {tool}:\n{observation}"

INVALID = "Your last reply was rejected by the guardrail: {message}\nRespond with one valid JSON action."

REFLECT = """That step failed: {error}{repeat}
Errors so far in this task:
{errors}
Reflect briefly on what went wrong and how to fix it. Reply as JSON: {{"reflection": "..."}}"""

REPEAT = "\nYou already sent this exact failing reply before. Do NOT repeat it; change it or try a different approach."

AFTER_REFLECT = "Now respond with your next action as JSON."

MAX_STEPS = "Step limit reached. Respond now with your best final answer as JSON."
