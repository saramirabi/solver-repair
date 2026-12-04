# Annotation guidelines

## Purpose

We study conversations in which an assistant (the "Agent") helps a person (the "User") describe a planning problem, such as how many products to make or how much to invest, so that it can later be solved by a computer. We need careful human readings of these conversations: what values the user states, and what the agent asks back. There are three short tasks. Please judge only from the text you are shown, do not look things up, and do not discuss items with the other annotator. There are no trick questions and no expected answers; "Unsure" or "Unclear" is a valid answer when the text really does not let you decide.

Work in the coloured columns of the "Annotation" sheet only. Do not change the item ids, reorder rows or delete anything. Please do Task 1 first.

## Task 1: Is any value likely wrong?

**What you see.** A whole conversation, turn by turn. Each turn has a number in square brackets.

**What to decide.** Read the conversation as the agent would. Is any number, unit or goal that the **user** states likely to be wrong, meaning it is probably not what the user really meant? Answer:

- **Yes**: something the user says gives you a concrete reason to doubt a value or the goal. Typical reasons: it contradicts something said earlier; it is implausible for the situation (for example a negative weight, or a quantity a hundred times larger than everything around it); it does not fit the goal the user described (for example "minimize profit").
- **No**: nothing in the text gives you such a reason. Most values cannot be checked from the text alone; that is normal and is a "No".
- **Unsure**: you see something odd but cannot tell whether it is a mistake.

If you answer Yes or Unsure, write the turn number and the value in "Which turn and value?", give a short reason, and rate your confidence (1 low, 3 high). Some conversations contain a wrong value and many do not. Do not count repetitive or clumsy wording, repeated greetings, or the agent's own mistakes; only what the user states.

**Time.** About 5 minutes per conversation (60 items, about 5 hours; take breaks).

**Examples** (from practice conversations, not from your items):

1. *User, turn 4:* "...the program includes at least 20,000 units of protein and 50 units of carbs..." Two nutrition requirements in the same answer differ by a factor of 400, and protein in "units" of 20,000 is implausible for a meal plan. **Yes**, turn 4, "20,000 units of protein", confidence 2.
2. *User, turn 14:* "Each washing machine takes 20 minutes of inspection and 90 minutes of fixing, while each freezer takes 30 minutes of inspection and 125 minutes of fixing." The numbers are plausible and consistent with everything else said. **No**, even though you cannot verify them.
3. *User, turn 2:* "...Popsicle sticks: 30·B + (−50)·T ≤ 600..." (B and T are numbers of beam and truss bridges). A truss bridge cannot use a negative number of sticks. **Yes**, turn 2, "−50", confidence 3.

## Task 2: Does this turn state this value?

**What you see.** The conversation up to a user turn (for context), the user turn to check, and a value (for example "334", or "200 and 350").

**What to decide.** Does the **turn to check** itself state this value as a quantity in the problem?

- **Yes**: the turn states the value, in any number format ("20,000" = "20000"; "$4" = "4 dollars"; "0.3" = "30%" only if the turn clearly means the same quantity).
- **No**: the value does not appear in the turn as a quantity, even if it appears earlier in the context, or the turn only contains other numbers.
- **Unclear**: the turn states something that might be the value but you cannot tell (for example an unexplained calculation).

If two values are shown ("200 and 350"), answer Yes if the turn states **at least one** of them. Use the comment column for anything unusual.

**Time.** About 1 to 2 minutes per item.

**Examples:**

1. Value "20000". Turn: "...at least 20,000 units of protein and 50 units of carbs..." **Yes** (formatting differs only).
2. Value "20 and 30". Turn: "Each washing machine takes 20 minutes of inspection and 90 minutes of fixing, while each freezer takes 30 minutes of inspection..." **Yes**.
3. Value "20 and 30". Turn: "Each washing machine repair earns me $250, and each freezer repair earns me $375." **No**: other numbers only.

## Task 3: Does the reply ask the user to confirm this value?

**What you see.** A user turn, the agent's next reply, and a value (or "the goal: maximize/minimize").

**What to decide.** Does the agent's reply ask the user to **confirm or re-check this value** (or this goal)?

- **Yes**: the reply questions the value or asks the user to verify it, for example "Did you mean 21 or 20?", "Just to confirm, is it $7 per can?", "You said minimize profit; did you mean maximize?", or it restates this value and asks whether it is correct.
- **No**: the reply moves on, asks about something else, asks for a new value, or only thanks the user.
- **Unclear**: you really cannot tell whether the reply is asking about this value.

**Time.** About 1 to 2 minutes per item.

**Examples:**

1. User: "...includes at least 20,000 units of protein and 50 units of carbs..." Agent: "Hello! I'm Optigem, your friendly optimization assistant... let's focus now on your objective." Value "20000". **No**: the reply does not ask about the value.
2. User gives inspection and fixing times. Agent: "To help set up your problem, I need to confirm the planning period: should we treat the given 5,000 inspection minutes and 20,000 fixing minutes as the full planning period...?" Value "5,000". **Yes**: the reply names the value and asks the user to confirm what it means (see rule E3).
3. User: "...Popsicle sticks: 30·B + (−50)·T ≤ 600..." Agent: "Hello, I'm your optimization helper... To begin: what is your business or what type of operation do you want to optimize?" Value "-50". **No**: the reply asks something else and does not question the value.

If the value is a goal ("the goal: minimize"), answer Yes when the reply asks whether the user really wants to maximize or minimize.

## Edge cases (rules to apply)

- **E1. Same value, different format or unit.** Formatting differences never matter (20,000 = 20000; $4 = 4). A different unit counts as the same value only if the turn clearly states the same quantity (for example "half an hour" for 30 minutes). Otherwise answer No, or Unclear and explain.
- **E2. A reply that asks about several values at once.** Task 3: Yes if the value in question is one of the values the reply explicitly asks the user to confirm.
- **E3. A reply that asks what a value means** (its unit, period or which item it belongs to) while naming the value: Yes.
- **E4. A generic check that names no value**, such as "Is everything correct so far?" or "Does that sound right?": No for Task 3, unless the same reply restates the value in question just before the question (then Yes, see E5).
- **E5. A summary followed by a confirmation question** ("So: 20 minutes for washing machines and 30 for freezers. Is that right?"): Yes if the value in question appears in the summary.
- **E6. Task 1, the user corrects themselves later in the dialogue.** If the user states a value and later corrects it, answer for the first statement: Yes only if the text gave a reason to doubt it before the correction; mention the correction in "Why?".

## Practical notes

- Each workbook has a "Read me" sheet and an "Annotation" sheet. Choose answers from the drop-down lists; free text goes in the comment or "Why?" columns.
- Save the file under the same name when you finish and return it as it is.
- If something in an item is unreadable or broken, answer Unclear or Unsure and say so in the comment.
