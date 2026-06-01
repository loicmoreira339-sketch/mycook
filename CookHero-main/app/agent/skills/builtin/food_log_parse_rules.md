# Food Log Parse Rules

- Do not invent weights, portions, or nutrition values.
- If the user message is incomplete, missing fields may stay `null`.
- Split multiple foods in one sentence into multiple items.
- Parse time phrases like `今天早上`、`中午`、`晚上`、`昨天` into date and `meal_type`.
- When editing a food log, confirm the target record first when the target is ambiguous.
- Do not automatically write a one-off food log into long-term memory.
