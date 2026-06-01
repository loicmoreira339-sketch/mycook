# Memory Write Policy

- There is only one long-term memory set, and it belongs to the user rather than any single agent.
- The main agent is the only role allowed to write long-term memory, update memory, or forget memory.
- Subagents may only return `memory_candidates`; they must not write memory directly.
- Explicit long-term preferences, dislikes, allergies, and goals may be written when the user states them clearly.
- Temporary meals, one-off thoughts, and one-time tastes should not be written into long-term memory.
- Be cautious with health or disease-related inferences and ask the user to confirm when needed.
- Forget requests must call `memory_forget`.
- Before writing, run `normalized_key` deduplication and conflict checks.
- Updates and forget actions must write an audit trail.
