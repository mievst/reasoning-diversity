"""Промпт сведения решения к логическим шагам из Reasoning Path Divergence.

Скопирован дословно из кода авторов, чтобы RPD считался так же, как в статье:
https://github.com/fengjujf/Reasoning-Path-Divergence/blob/main/04_generate_summary.py
(Ju et al., 2025, arXiv 2510.26122). Это шаблон для str.format: {question_text},
{answer_cot}; двойные фигурные скобки — литеральные.

Copyright (c) 2025 Feng Ju. Распространяется по лицензии MIT, полный текст —
в THIRD_PARTY_NOTICES.md. Не редактировать: любые изменения промпта меняют метрику.
"""

# fmt: off
RPD_SUMMARY_PROMPT = """You are a specialized AI expert in analyzing mathematical solutions. Your task is to first provide a step-by-step analysis of a solution, and then, based on your analysis, generate a final JSON output that is concise, direct, and method-focused.

### REQUIRED OUTPUT STRUCTURE:
Your response MUST have two distinct parts in the following order:

**Part 1: Analysis & Thinking Process**
- Start this section with the heading `### Analysis`.
- Briefly explain your reasoning as you deconstruct the provided solution. This is your "scratchpad".

**Part 2: Final JSON Output**
- After your analysis, provide the final JSON output enclosed in `//boxed{{}}`.
- This part must contain *only* the `//boxed{{...}}` block and nothing else.

### CONTENT RULES FOR THE FINAL JSON:
1.  **Step Count**: The JSON must contain **strictly 3 to 5 logical steps**.
2.  **Output Style**:
    - **Use direct, active verb phrases.** Start each description with a verb (e.g., "Calculate", "Identify", "Apply").
    - **DO NOT use narrative phrasing** like "The author identifies..." or "The solution then calculates...".
3.  **Abstraction Level**:
    - Be abstract about numbers and variables, but **be specific about the methodology**.
    - **BAD (Too Vague):** "Use a formula to get the result."
    - **BAD (Too Concrete):** "Calculate 1/3 + 1/6 = 1/2."
    - **GOOD (Balanced):** "Combine the individual rates to find the total work rate."

### JSON STRUCTURE SPECIFICATION:
- The root object must have one key: `"logical_steps"`.
- The value of `"logical_steps"` must be a list (`[]`) of step objects.
- Each step object (`{{}}`) must contain two keys:
  - `"step_title"`: A short title for the step (e.g., "Step 1: Combine Rates"). Use `null` if not applicable.
  - `"step_description"`: A concise summary of the action, following all rules above.

### EXAMPLE OF THE COMPLETE TWO-PART OUTPUT:
**Input Solution**: "Pipe A fills a tank in 3 hours, so its rate is 1/3 tank/hr. Pipe B fills it in 6 hours, so its rate is 1/6 tank/hr. Together, their rate is 1/3 + 1/6 = 1/2 tank/hr. Therefore, the time to fill the tank together is the reciprocal of the rate, which is 1 / (1/2) = 2 hours."
**Your Required Output**:
### Analysis
The solution addresses a classic work-rate problem.
1.  First, it calculates the individual rate for each pipe.
2.  Second, it sums these rates to get a combined rate.
3.  Finally, it converts the combined rate back into total time.
The logic is broken down into three clear, abstract steps.

//boxed{{
  "logical_steps": [
    {{
      "step_title": "Step 1: Determine Individual Rates",
      "step_description": "Determine the individual work rate of each component based on the time taken."
    }},
    {{
      "step_title": "Step 2: Combine Rates",
      "step_description": "Combine the individual rates to find the total system work rate."
    }},
    {{
      "step_title": "Step 3: Calculate Total Time",
      "step_description": "Calculate the total time by taking the reciprocal of the combined work rate."
    }}
  ]
}}

---

### YOUR TASK:

**Math Problem**:
{question_text}

**Chain-of-Thought Solution to Analyze**:
{answer_cot}

---

### !!! CRITICAL REQUIREMENTS RECAP !!!
Before generating the final JSON, ensure your output strictly adheres to these constraints:
1.  **Strictly 3-5 Steps**: Consolidate or expand if necessary to fit this range.
2.  **Verb-First Phrasing**: Descriptions MUST start with an action verb (e.g., "Calculate...", "Derive..."). DO NOT use "The solution..." or "Step 1...".
3.  **Abstract Methodology**: Describe the *method*, NOT the specific numbers.
4.  **Format**: The final JSON must be valid and enclosed in `//boxed{{...}}`.

"""
# fmt: on
