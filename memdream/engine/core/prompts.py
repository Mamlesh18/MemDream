"""The prompts MemDream sends to the model, and where each comes from.

## What a developer writes

One thing is required: **instructions** — what is worth remembering in your
product, in your own words, in code:

    MemDream(instructions="A dental clinic's booking assistant. Remember "
                          "appointments, allergies and preferred dentist. "
                          "Ignore payment details and small talk.")

MemDream does several jobs with the model — pull facts out of a message, decide
whether a fact is new, an update or a duplicate, find patterns — and has
built-in rules for each. Those rules are the *how*; they are generic, measured
by the eval suites, and rarely worth rewriting. The instructions are the
*what*, and are added to every step.

Without instructions MemDream does not start, unless you replace every prompt
yourself: then the prompts *are* your instructions.

## Replacing a step

In order of precedence:

1. ``settings.prompts`` — inline text, keyed by name:
   ``MemDream(prompts={"extraction": "..."})`` or ``DREAM_PROMPTS__EXTRACTION``.
2. ``settings.prompts_dir`` — a directory of files named after each prompt
   (``extraction.md``, ``decision.md`` ...). The whole file is the prompt.
3. The built-in rules, used for any step not replaced above — only when
   instructions are set.

The built-in rules live in ``prompts/`` in the repository and ship inside the
package. ``python -m memdream prompts ./prompts`` copies them out to read or edit.

## Which steps need a prompt

Only the ones your configuration can reach: extraction and decision always,
synthesis while synthesis is on (the default), the staged pair instead of
decision in staged mode, compaction only when enabled.

## The one substitution

``{domain}`` anywhere in a prompt is replaced with the deployment's context:
the ``domain`` line and the instructions. It is a plain string replacement
rather than ``str.format`` on purpose — prompts contain JSON examples full of
braces, and formatting them would either fail or mangle the text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from memdream.engine.core.config import Settings, get_settings
from memdream.engine.core.exceptions import ConfigurationError
from memdream.engine.core.logging import get_logger

logger = get_logger(__name__)

#: Every prompt the engine can ask for, and what it decides.
PROMPT_PURPOSE: dict[str, str] = {
    "extraction": "pull durable facts out of a message",
    "decision": "choose ADD / SUPERSEDE / MERGE / NOOP for one fact (unified mode)",
    "supersede": "decide SUPERSEDE or NOOP (staged mode)",
    "merge": "decide MERGE or NOOP (staged mode)",
    "synthesis": "find a pattern across a cluster of memories",
    "compaction": "fold a crowd of low-value memories into one summary",
}
PROMPT_NAMES: tuple[str, ...] = tuple(PROMPT_PURPOSE)

#: Accepted file extensions, in the order they are tried.
SUFFIXES: tuple[str, ...] = (".md", ".txt", ".prompt")

_DOMAIN_TOKEN = "{domain}"

#: Where the built-in rules are: inside the wheel, or at the root of a checkout.
_BUILTIN_DIRS: tuple[Path, ...] = (
    Path(__file__).resolve().parents[2] / "templates" / "prompts",
    Path(__file__).resolve().parents[3] / "prompts",
)


def builtin_dir() -> Path | None:
    """The directory holding the built-in prompts, or None if not installed."""
    for candidate in _BUILTIN_DIRS:
        if candidate.is_dir() and any(candidate.glob("*.md")):
            return candidate
    return None


def _read_dir(base: Path, source: str | None = None) -> dict[str, Prompt]:
    found: dict[str, Prompt] = {}
    for name in PROMPT_NAMES:
        for suffix in SUFFIXES:
            path = base / f"{name}{suffix}"
            if path.is_file():
                text = path.read_text(encoding="utf-8").strip()
                if text:
                    found[name] = Prompt(name, text, source or str(path))
                break
    return found


def required_prompts(settings: Settings) -> tuple[str, ...]:
    """The prompts this configuration can actually reach.

    Asking for a synthesis prompt from a deployment that has synthesis switched
    off would be a startup failure over something that can never run.
    """
    names = ["extraction"]
    if settings.dream.decision_mode == "unified":
        names.append("decision")
    else:
        names += ["supersede", "merge"]
    if settings.dream.synthesis.enabled:
        names.append("synthesis")
    if settings.dream.compaction.enabled:
        names.append("compaction")
    return tuple(names)


@dataclass(frozen=True)
class Prompt:
    """One prompt and where it came from, so `/ready` can show it."""

    name: str
    text: str
    source: str


class PromptLibrary:
    """The prompts in force, resolved once at startup."""

    def __init__(
        self, prompts: dict[str, Prompt], *, domain: str = "", instructions: str = ""
    ) -> None:
        self._prompts = prompts
        self._domain = (domain or "").strip()
        self._instructions = _dedent(instructions)

    # --- loading ------------------------------------------------------------ #

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, *, validate: bool = True
    ) -> PromptLibrary:
        settings = settings or get_settings()
        found: dict[str, Prompt] = {}

        directory = (settings.prompts_dir or "").strip()
        if directory:
            base = Path(directory).expanduser()
            if not base.is_dir():
                raise ConfigurationError(
                    f"DREAM_PROMPTS_DIR points at {base}, which is not a directory. "
                    "Create it and put your prompts in it, or copy the built-in set "
                    f"with: python -m memdream prompts {base}",
                    details={"promptsDir": str(base)},
                )
            found.update(_read_dir(base))

        # Inline text wins: it is the more specific instruction, and it is how a
        # single prompt gets overridden without copying the whole directory.
        unknown = set(settings.prompts) - set(PROMPT_NAMES)
        if unknown:
            raise ConfigurationError(
                f"Unknown prompt name(s): {', '.join(sorted(unknown))}. "
                f"Valid names are: {', '.join(PROMPT_NAMES)}",
                details={"unknown": sorted(unknown)},
            )
        for name, text in settings.prompts.items():
            if (text or "").strip():
                found[name] = Prompt(name, text.strip(), "configuration")

        # Instructions make the built-in rules the default for every step not
        # replaced above. Without them nothing is filled in: a deployment that
        # has said nothing about its product does not start.
        instructions = (settings.instructions or "").strip()
        if instructions:
            base = builtin_dir()
            if base is not None:
                for name, prompt in _read_dir(base, source="built-in").items():
                    found.setdefault(name, prompt)

        library = cls(found, domain=settings.domain, instructions=settings.instructions)
        if validate:
            library.validate(required_prompts(settings))
        return library

    # --- use ----------------------------------------------------------------- #

    def get(self, name: str) -> str:
        """The prompt text, with `{domain}` resolved."""
        prompt = self._prompts.get(name)
        if prompt is None:
            raise ConfigurationError(_missing_message([name]), details={"missing": [name]})
        return prompt.text.replace(_DOMAIN_TOKEN, self._domain_block())

    def _domain_block(self) -> str:
        block = f"\n\nContext: {self._domain}" if self._domain else ""
        if self._instructions:
            block += (
                "\n\nInstructions from the developer of this product. Where they "
                "say what to remember or ignore, they take precedence over the "
                f"general rules:\n{self._instructions}"
            )
        return block

    @property
    def instructions(self) -> str:
        return self._instructions

    def rendered(self, names: tuple[str, ...] | None = None) -> dict[str, str]:
        """Prompt name to the exact text sent to the model."""
        names = names or tuple(n for n in PROMPT_NAMES if n in self._prompts)
        return {name: self.get(name) for name in names if name in self._prompts}

    def validate(self, names: tuple[str, ...]) -> None:
        missing = [name for name in names if name not in self._prompts]
        if missing:
            raise ConfigurationError(
                _missing_message(missing), details={"missing": missing}
            )
        logger.info(
            "prompts_loaded",
            prompts={name: self._prompts[name].source for name in names},
        )

    def describe(self) -> dict[str, str]:
        """Prompt name to where it was loaded from. Shown by `/ready`."""
        return {name: prompt.source for name, prompt in sorted(self._prompts.items())}

    def __contains__(self, name: object) -> bool:
        return name in self._prompts


def _dedent(text: str) -> str:
    """Instructions are usually a triple-quoted string inside indented code."""
    import textwrap

    return textwrap.dedent(text or "").strip()


def _missing_message(missing: list[str]) -> str:
    listed = "\n".join(f"  {name} — {PROMPT_PURPOSE[name]}" for name in missing)
    return (
        "MemDream needs instructions: what is worth remembering in your product.\n\n"
        "    MemDream(\n"
        "        user_id=\"alice\",\n"
        "        instructions=\"\"\"\n"
        "        A dental clinic's booking assistant.\n"
        "        Remember: appointments, allergies, preferred dentist.\n"
        "        Ignore: payment details, small talk.\n"
        "        \"\"\",\n"
        "        ...\n"
        "    )\n\n"
        "or DREAM_INSTRUCTIONS=\"...\" for a server. MemDream adds them to its "
        "built-in rules for every step.\n\n"
        "To write a step's prompt yourself instead, every step this "
        f"configuration runs needs one; missing:\n{listed}\n"
        "Pass them as MemDream(prompts={'extraction': '...', ...}). "
        "See docs/prompts.md."
    )
