"""Prompt variations from the paper (Section 3, Table 4), plus our own.

Each variation decides how the per-turn "move prompt" (the user message carrying
Stockfish's move) is worded. Select one with BaselineConfig.prompt_variation.

Implemented:
  baseline     -- "Nd7"
  move_repeat  -- "Move: Nf6,\nPrevious Moves: 1. Nf3 d5 2. d4 e6 ..."
  move_ilgrem  -- "Move: Nd7", becoming "Move: Nd7 (moves b2, c5 are illegal)." once
                  the model has tried b2 and c5 on this turn

Implemented, not from the paper:
  fresh_chat   -- same text as move_repeat, but every turn is a brand-new chat: one
                  user message holding the initial prompt and the move prompt, with
                  no earlier messages sent

Not yet implemented (from the paper): int_illegal, int_rules, rsn_simple, rsn_cot, rsn_dropcot, dsc_base.
"""

from typing import Callable, Sequence


def format_movetext(san_by_ply: list[str]) -> str:
    parts = []
    for i, san in enumerate(san_by_ply):
        if i % 2 == 0:
            parts.append(f"{i // 2 + 1}.")
        parts.append(san)
    return " ".join(parts)


def _baseline_move_prompt(move_san: str, san_by_ply: list[str]) -> str:
    return move_san


def _move_repeat_move_prompt(move_san: str, san_by_ply: list[str]) -> str:
    # The paper appends "every move made in the game", so the history includes the
    # engine move just played (its example list ends on a white move, Bg2). The
    # message stays in the conversation, so the repetition persists on every turn --
    # the paper notes the effect only appears when it's kept throughout.
    return f"Move: {move_san},\nPrevious Moves: {format_movetext(san_by_ply)}"


def _move_ilgrem_move_prompt(move_san: str, san_by_ply: list[str]) -> str:
    return f"Move: {move_san}"


def format_illegal_reminder(move_san: str, illegal_moves: Sequence[str]) -> str:
    """The move_ilgrem prompt after a rejected attempt. `illegal_moves` holds this
    turn's illegal attempts only; repeats are listed once, in first-tried order."""
    unique_moves = ", ".join(dict.fromkeys(illegal_moves))
    return f"Move: {move_san} (moves {unique_moves} are illegal)."


MOVE_PROMPT_FORMATTERS: dict[str, Callable[[str, list[str]], str]] = {
    "baseline": _baseline_move_prompt,
    "move_repeat": _move_repeat_move_prompt,
    "move_ilgrem": _move_ilgrem_move_prompt,
    # A fresh chat has no memory of the game, so the move list has to be in the message.
    # Reusing move_repeat's wording leaves chat history as the only difference between
    # the two.
    "fresh_chat": _move_repeat_move_prompt,
}

# Variations that discard the chat history and resend the initial prompt every turn.
FRESH_CHAT_VARIATIONS = frozenset({"fresh_chat"})

# Variations whose replies may start with a move number ("3... e6"), which is skipped
# before reading the move. A fresh chat's only example of a reply format is the
# numbered "Previous Moves" record, so models continue it scoresheet-style; the
# other variations keep the paper's strict first-token rule.
MOVE_NUMBER_PREFIX_VARIATIONS = frozenset({"fresh_chat"})

# Variations that tell the model which moves it already tried illegally this turn.
ILLEGAL_REMINDER_VARIATIONS = frozenset({"move_ilgrem"})

PROMPT_VARIATIONS = tuple(MOVE_PROMPT_FORMATTERS)


def format_move_prompt(variation: str, move_san: str, san_by_ply: list[str]) -> str:
    """`san_by_ply` is the full game so far, including `move_san` as its last entry."""
    return MOVE_PROMPT_FORMATTERS[variation](move_san, san_by_ply)
