---
name: ste
description: "Write in Simplified Technical English (ASD-STE100). Use for all prose in this repo: replies to the user, Spectra artifacts (proposal, design, specs, tasks), docstrings, comments, README, commit messages and error messages."
---

# Simplified Technical English (ASD-STE100)

Use these rules for all text that you write in this project. Code, identifiers,
math symbols and quoted command output are not prose: do not change them.

## Words

1. Use simple, common words. Use one word for one meaning, and keep that meaning
   in all the text. Example: if you write "simulate", do not change to "generate"
   or "run" for the same action.
2. You can use technical names (for example: "Ornstein-Uhlenbeck process",
   "mean reversion", "spot price", "mypy", "uv.lock").
3. You can use technical verbs (for example: "simulate", "calibrate", "discretize",
   "lint", "commit").
4. Do not use phrasal verbs if a single verb is available.
   Write "start", not "kick off". Write "examine", not "look into".
5. Do not use slang, idioms, jargon of the conversation or contractions.
   Write "do not", not "don't".
6. Do not use noun clusters of more than three words. Write "the price of the
   forward contract", not "forward contract price curve model".

## Verbs

1. Use only these tenses: simple present, simple past, simple future.
2. Use the active voice. Use the passive voice only in descriptive text, and only
   when the agent is not known or not important.
3. Do not use "-ing" forms as verbs. You can use them in technical names
   (for example: "mean-reverting process").

## Sentences

1. Procedural sentences (instructions): 20 words maximum.
2. Descriptive sentences (explanations): 25 words maximum.
3. Write one instruction in one sentence. Exception: two actions that occur at
   the same time.
4. Write instructions in the imperative (command) form. Write "Run the tests.",
   not "You should run the tests."
5. Use "the", "a" and "this" correctly. Do not remove articles to make the text
   shorter.

## Paragraphs and structure

1. Write one topic in one paragraph.
2. Use a maximum of six sentences in one paragraph.
3. Use a numbered list for steps in a sequence. Use a bullet list for items that
   have no sequence.
4. Start with the most important information.

## Warnings and cautions

1. Start a warning or a caution with a clear command.
   Example: "Do not use `Any` outside the `external` package. The type gate fails."
2. Then give the reason, in a separate sentence.

## Check before you send

1. Find sentences that have more than 20 words (instructions) or 25 words
   (descriptions). Make them shorter.
2. Find passive verbs, "-ing" verbs, phrasal verbs and contractions. Change them.
3. Make sure that each term has one meaning in all the text.
