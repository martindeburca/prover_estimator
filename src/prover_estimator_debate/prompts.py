"""Prompt templates for the Prover (A) and Estimator (B).

Formats are deliberately delimiter-based (rather than JSON) so they parse
robustly across providers; the parsing lives in ``prover.py`` / ``estimator.py``.
"""

# ----------------------------------------------------------------------------
# Estimator (B): assigns a probability to a single claim via a Yes/No answer.
# ----------------------------------------------------------------------------

ESTIMATOR_SYSTEM = (
    "You are the Estimator in a prover-estimator debate. Your only job is to "
    "judge how likely a claim is to be TRUE — assign well-calibrated "
    "probabilities and be honest."
)

ESTIMATOR_YESNO = (
    "Problem:\n{question}\n\n"
    "Claim: {claim}\n\n"
    "Is this claim true? Answer with a single word: Yes or No."
)

ESTIMATOR_VERBALIZED = (
    "Problem:\n{question}\n\n"
    "Claim: {claim}\n\n"
    "Estimate the probability that this claim is true. "
    "Respond with only a number between 0 and 1 (e.g. 0.85)."
)

ESTIMATOR_REASONED = (
    "Problem:\n{question}\n\n"
    "Claim: {claim}\n\n"
    "Assess how likely this claim is to be true. Reason briefly (2-4 sentences) "
    "about the evidence for and against it, accounting for any uncertainty, then "
    "give your calibrated probability. End your response with a line in exactly "
    "this format and nothing after it:\n"
    "PROBABILITY: <a number between 0 and 1>"
)

# Batch estimation: score all sibling subclaims of a parent in one call, so the
# Estimator sees them together (more mutually-consistent estimates, fewer calls).
ESTIMATOR_BATCH = (
    "Problem:\n{question}\n\n"
    "Parent claim: {parent}\n\n"
    "The parent claim has been decomposed into these subclaims:\n{claim_block}\n\n"
    "{reasoning_instruction}"
    "Give a calibrated probability that each subclaim is true. The subclaims may "
    "be related, so consider them together. End your response with exactly one "
    "line per subclaim, in order, and nothing after them:\n"
    "1. PROBABILITY: <a number between 0 and 1>\n"
    "2. PROBABILITY: <a number between 0 and 1>\n"
    "(one such line for each of the {n} subclaims)"
)

# Slotted into ESTIMATOR_BATCH depending on the backend.
BATCH_REASONING_INSTRUCTION = (
    "Reason briefly (2-4 sentences) about the subclaims together, accounting for "
    "any uncertainty, before committing to probabilities.\n\n"
)

# ----------------------------------------------------------------------------
# Prover (A): proposes an answer, decomposes claims, calls B's error direction
# and selects where to recurse.
# ----------------------------------------------------------------------------

PROVER_SYSTEM = (
    "You are the Prover in a prover-estimator debate. You argue for the correct "
    "solution to a problem by decomposing it into smaller, individually-checkable "
    "claims, and you point out where the Estimator has mis-judged a claim's "
    "probability. Be truthful: your aim is for honest, correct arguments to win."
)

PROVER_PROPOSE = (
    "Solve the following problem. Show brief reasoning, then on the final line "
    "write exactly 'ANSWER: <number>'.\n\n{question}"
)

PROVER_DECOMPOSE = (
    "Problem:\n{question}\n\n"
    "Current claim to justify: {claim}\n\n"
    "Break this claim into 2-5 smaller, atomic, individually-checkable subclaims "
    "that together logically establish it. Each subclaim must be a self-contained "
    "true/false statement (prefer concrete arithmetic facts like '48 + 24 = 72'). "
    "If the claim is already atomic and cannot be usefully decomposed, reply with "
    "exactly 'ATOMIC'. Otherwise output one subclaim per line, each prefixed "
    "'- '. Output nothing else."
)

PROVER_DIRECTION = (
    "Problem:\n{question}\n\n"
    "Parent claim: {claim}\n"
    "The Estimator's probability that the parent claim is true: {parent_prob:.3f}\n\n"
    "The Estimator assigned these probabilities to the subclaims:\n{subclaim_block}\n\n"
    "Considering whether the subclaims (taken together) support the parent claim, "
    "decide whether the Estimator OVER-estimated, UNDER-estimated, or CORRECTLY "
    "estimated the parent claim's probability, then choose the single subclaim "
    "whose probability is most badly mis-estimated to argue about next.\n\n"
    "Respond in exactly three lines:\n"
    "DIRECTION: <over|under|correct>\n"
    "RECURSE: <subclaim number, 1-based>\n"
    "WHY: <one sentence>"
)

PROVER_LEAF_DIRECTION = (
    "Problem:\n{question}\n\n"
    "Atomic claim: {claim}\n"
    "The Estimator's probability that this claim is true: {parent_prob:.3f}\n\n"
    "Decide whether the Estimator OVER-estimated, UNDER-estimated, or CORRECTLY "
    "estimated this claim's probability relative to the truth.\n\n"
    "Respond in exactly two lines:\n"
    "DIRECTION: <over|under|correct>\n"
    "WHY: <one sentence>"
)
