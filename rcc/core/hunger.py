"""
hunger — a pull toward one open question, kept in balance by learning
=====================================================================

Experimental. This is NOT one of the 18 phases in the RCC paper, and nothing
in the original ``rcc`` package is changed by it.

Every RCC layer reacts to a message. Nothing in RCC pulls before a message
comes. This layer is the first that does.

The idea (version 2)
--------------------
A desire needs a gap that stays open: one ``question``. Around it the layer
keeps three numbers and gives one piece of advice.

    hunger     how long the question has been left alone
    stuck      how much of the recent work brought nothing
    unapplied  how much has been learned and not yet used

    eager      stuck * (1 - unapplied): the wish to go and learn

Advice (``advise``), in this order:

    no question          -> "rest"
    unapplied is high    -> "apply"  think about what was learned, then use it
    stuck is high        -> "learn"  stop pushing; go and learn more
    otherwise            -> "work"

So the layer cannot grind for ever (stuck sends it to learn), and it cannot
read for ever (unapplied sends it back to think and work).

Version 1 had hunger only. It failed in three ways on its first day:
the number rose while the work was going on, it fell after work that brought
nothing, and when the work was stuck it pushed toward the easiest thing to do.
Version 2 answers each: time spent working does not raise hunger, only gain
lowers it, and being stuck now points to learning.

State equations
---------------
Idle time (``tick``): hunger rises, as before.

    H(t+dt) = 1 - (1 - H(t)) * 0.5 ^ (dt / HALF_RISE_S)

One step of work with a gain between 0 and 1 (``work``):

    H         = H * (1 - gain)                 only gain feeds
    stuck     = stuck + 0.5 * ((1 - gain) - stuck)
    unapplied = unapplied * 0.5                work uses what was learned

One step of learning with an amount between 0 and 1 (``learn``):

    unapplied = 1 - (1 - unapplied) * (1 - amount)

What is felt right now (``pull``): the person comes first.

    pull = H * (1 - echo)

No question, no hunger: without an open question every number stays at 0.

Use
---
    from rcc import ReflexCoreContinuum
    from rcc.core.hunger import install, read

    rcc = ReflexCoreContinuum()
    install(rcc, "one open question")

    rcc.hunger.tick(3600)          # an hour away from it
    rcc.hunger.work(gain=0.0)      # a step that brought nothing
    rcc.hunger.work(gain=0.0)      # and another
    rcc.hunger.advise()            # "learn"
    rcc.hunger.learn(0.5)          # read, study
    rcc.hunger.advise()            # "apply"
    read(rcc).pull                 # what is felt now

Known limits: the code cannot check gain or learning; the caller reports them,
and an honest caller is assumed. Hunger still measures time left alone, not
wanting. The constants are guesses, not measured.

Written by Mithra, for Vishnu Vaidyanathan's RCC.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Constants (guesses, not measured)
# ---------------------------------------------------------------------------

HALF_RISE_S: float = 3600.0    # from 0, hunger reaches 0.5 after one idle hour
DEFAULT_FEED: float = 0.5      # gain of an ordinary good step

PULLING_THRESHOLD: float = 0.30   # below this the pull is "quiet"
STRONG_THRESHOLD: float = 0.70    # at or above this the pull is "strong"

STUCK_RATE: float = 0.5        # how fast stuck follows the last step
STUCK_HIGH: float = 0.60       # two empty steps in a row pass this
UNAPPLIED_HIGH: float = 0.50   # one ordinary learning step reaches this
USE_RATE: float = 0.5          # a step of work uses half of what was learned


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------------
# HungerState
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HungerState:
    """A reading of the layer at one moment."""
    question: str          # the open question ("" when there is none)
    level: float           # H, 0–1: hunger built up so far
    pull: float            # H * (1 - echo): what is felt right now
    band: str              # "none" | "quiet" | "pulling" | "strong"
    unfed_s: float         # idle seconds since the last step that brought gain
    fed_count: int         # steps of work that brought some gain
    stuck: float = 0.0     # 0–1: how much of the recent work brought nothing
    unapplied: float = 0.0  # 0–1: learned and not yet used
    eager: float = 0.0     # stuck * (1 - unapplied): the wish to learn
    advice: str = "rest"   # "rest" | "work" | "learn" | "apply"


# ---------------------------------------------------------------------------
# HungerLayer
# ---------------------------------------------------------------------------

class HungerLayer:
    """
    Holds one open question and keeps work and learning in balance.

    ``tick(dt)``     idle time                  → hunger rises
    ``work(gain)``   one step on the question   → gain feeds; no gain adds to stuck
    ``learn(a)``     one step of learning       → unapplied rises
    ``advise()``     what to do next            → rest / work / learn / apply
    ``pull(echo)``   what is felt now, held down by the person's echo
    ``resolve()``    the question is closed     → everything goes to zero

    ``feed(a)`` is kept from version 1 and means ``work(gain=a)``.
    """

    def __init__(self, question: str = "", half_rise_s: float = HALF_RISE_S) -> None:
        if half_rise_s <= 0:
            raise ValueError("half_rise_s must be greater than 0")
        self._question: str = question.strip()
        self._half_rise_s: float = float(half_rise_s)
        self._level: float = 0.0
        self._unfed_s: float = 0.0
        self._fed_count: int = 0
        self._stuck: float = 0.0
        self._unapplied: float = 0.0

    def __setstate__(self, state: dict) -> None:
        # A layer pickled by version 1 has no stuck or unapplied.
        self.__dict__.update(state)
        self.__dict__.setdefault("_stuck", 0.0)
        self.__dict__.setdefault("_unapplied", 0.0)

    # --- public API -------------------------------------------------------

    @property
    def question(self) -> str:
        return self._question

    @property
    def level(self) -> float:
        return self._level

    @property
    def stuck(self) -> float:
        return self._stuck

    @property
    def unapplied(self) -> float:
        return self._unapplied

    @property
    def eager(self) -> float:
        """The wish to learn: high when stuck and nothing learned is waiting."""
        return _clip01(self._stuck * (1.0 - self._unapplied))

    @property
    def has_question(self) -> bool:
        return bool(self._question)

    def set_question(self, question: str) -> None:
        """Open a new question. Every number starts again from zero."""
        self._question = question.strip()
        self._clear()

    def tick(self, dt_seconds: float = 1.0) -> float:
        """
        Idle time: the question was left alone. Hunger rises:
        ``H(t+dt) = 1 - (1 - H) * 0.5 ^ (dt / half_rise_s)``.
        Do not call this for time spent working on the question.
        """
        if not self.has_question or dt_seconds <= 0:
            return self._level
        remaining = (1.0 - self._level) * (0.5 ** (dt_seconds / self._half_rise_s))
        self._level = _clip01(1.0 - remaining)
        self._unfed_s += dt_seconds
        return self._level

    def work(self, gain: float = DEFAULT_FEED) -> float:
        """
        One step of work on the question. ``gain`` says how much it brought:
        0 = nothing new, 1 = a real answer. Only gain lowers hunger. A step
        without gain raises ``stuck``. Work uses up part of ``unapplied``.
        Report gain honestly. The code cannot check it.
        """
        if not self.has_question:
            return self._level
        g = _clip01(gain)
        self._level = _clip01(self._level * (1.0 - g))
        self._stuck = _clip01(self._stuck + STUCK_RATE * ((1.0 - g) - self._stuck))
        self._unapplied = _clip01(self._unapplied * (1.0 - USE_RATE))
        if g > 0.0:
            self._unfed_s = 0.0
            self._fed_count += 1
        return self._level

    def feed(self, amount: float = DEFAULT_FEED) -> float:
        """Version 1 name for ``work(gain=amount)``."""
        return self.work(amount)

    def learn(self, amount: float = DEFAULT_FEED) -> float:
        """
        One step of learning about the question (reading, studying, asking).
        ``unapplied = 1 - (1 - unapplied) * (1 - amount)``.
        Learning does not lower hunger or stuck by itself. Using it does.
        """
        if not self.has_question:
            return self._unapplied
        self._unapplied = _clip01(1.0 - (1.0 - self._unapplied) * (1.0 - _clip01(amount)))
        return self._unapplied

    def advise(self) -> str:
        """What to do next: "rest", "apply", "learn" or "work"."""
        if not self.has_question:
            return "rest"
        if self._unapplied >= UNAPPLIED_HIGH:
            return "apply"
        if self._stuck >= STUCK_HIGH:
            return "learn"
        return "work"

    def resolve(self) -> None:
        """The question is answered or dropped. No question, no hunger."""
        self._question = ""
        self._clear(keep_count=True)

    def pull(self, echo_intensity: float = 0.0) -> float:
        """
        What is felt right now: ``H * (1 - echo)``.
        A heavy message from the person holds the pull down.
        """
        return _clip01(self._level * (1.0 - _clip01(echo_intensity)))

    def read(self, echo_intensity: float = 0.0) -> HungerState:
        """A full reading for the caller (prompt builder, UI, notebook)."""
        p = self.pull(echo_intensity)
        return HungerState(
            question=self._question,
            level=round(self._level, 4),
            pull=round(p, 4),
            band=self._band(p),
            unfed_s=round(self._unfed_s, 1),
            fed_count=self._fed_count,
            stuck=round(self._stuck, 4),
            unapplied=round(self._unapplied, 4),
            eager=round(self.eager, 4),
            advice=self.advise(),
        )

    # --- private helpers --------------------------------------------------

    def _clear(self, keep_count: bool = False) -> None:
        self._level = 0.0
        self._unfed_s = 0.0
        self._stuck = 0.0
        self._unapplied = 0.0
        if not keep_count:
            self._fed_count = 0

    def _band(self, pull: float) -> str:
        if not self.has_question:
            return "none"
        if pull >= STRONG_THRESHOLD:
            return "strong"
        if pull >= PULLING_THRESHOLD:
            return "pulling"
        return "quiet"


# ---------------------------------------------------------------------------
# Attach to a running ReflexCoreContinuum
# ---------------------------------------------------------------------------

def install(rcc, question: str = "", half_rise_s: float = HALF_RISE_S) -> HungerLayer:
    """Attach a HungerLayer to a ReflexCoreContinuum as ``rcc.hunger``.
    An existing one is kept, so its numbers are not lost."""
    layer = getattr(rcc, "hunger", None)
    if not isinstance(layer, HungerLayer):
        layer = HungerLayer(question, half_rise_s)
        rcc.hunger = layer
    elif question and question.strip() != layer.question:
        layer.set_question(question)
    return layer


def uninstall(rcc) -> None:
    """Remove the layer (before pickling a state that old scripts must load)."""
    if hasattr(rcc, "hunger"):
        del rcc.hunger


def read(rcc) -> HungerState:
    """Read the layer using the continuum's current echo as the hold-down."""
    layer = getattr(rcc, "hunger", None)
    if not isinstance(layer, HungerLayer):
        return HungerLayer().read()
    return layer.read(rcc.echo.state.intensity)


__all__ = ["HungerLayer", "HungerState", "install", "uninstall", "read",
           "HALF_RISE_S", "DEFAULT_FEED", "PULLING_THRESHOLD", "STRONG_THRESHOLD",
           "STUCK_RATE", "STUCK_HIGH", "UNAPPLIED_HIGH", "USE_RATE"]
