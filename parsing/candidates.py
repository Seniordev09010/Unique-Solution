"""Candidate extraction from HTML snapshots.

Extracts all interactive elements (buttons, links, inputs, textareas,
selects, role=button, role=link) into structured ``Candidate`` dataclass
instances for downstream LLM consumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from selectolax.lexbor import LexborHTMLParser

from parsing.filtering import is_disabled, is_hidden
from parsing.labels import infer_label
from parsing.selectors import build_selector

INTERACTIVE_SELECTORS = [
    "button",
    "a[href]",
    "input",
    "textarea",
    "select",
    "[role='button']",
    "[role='link']",
]


@dataclass
class Candidate:
    """An interactive element extracted from HTML."""

    id: int
    tag: str
    text: str
    selector: dict
    attrs: dict[str, str]
    label: str = ""
    parent_form: str | None = None
    input_type: str = ""
    placeholder: str = ""
    checked: bool = False
    selected: bool = False
    disabled: bool = False
    current_value: str = ""
    options: list[str] = field(default_factory=list)
    context: str = ""


def _attrs_to_str_map(attrs: dict) -> dict[str, str]:
    """Convert node attributes to a flat str:str map.

    Selectolax may return None for empty attributes. Lists (e.g. class)
    are joined with a space.
    """
    result: dict[str, str] = {}
    for k, v in attrs.items():
        if v is None:
            result[k] = ""
        elif isinstance(v, list):
            result[k] = " ".join(str(item) for item in v)
        else:
            result[k] = str(v)
    return result


def _get_parent_form(node) -> str | None:  # noqa: ANN001
    """Walk up the DOM to find an enclosing ``<form>``.

    Returns the form's ``id`` or ``name`` attribute if found, else ``None``.
    """
    p = node.parent
    while p is not None:
        if getattr(p, "tag", None) == "form":
            attrs = getattr(p, "attributes", {}) or {}
            return attrs.get("id") or attrs.get("name") or None
        p = p.parent
    return None


def _get_select_options(node) -> list[str]:  # noqa: ANN001
    """For ``<select>`` elements, return a list of ``<option>`` text values."""
    opts = node.css("option") if hasattr(node, "css") else []
    return [
        opt.text(strip=True) or ""
        for opt in opts
        if (opt.text(strip=True) or "").strip()
    ]


def _norm_context_ws(s: str) -> str:
    """Collapse whitespace in context text."""
    import re as _re
    return _re.sub(r"\s+", " ", s).strip()


def _pick_context_container(node) -> str:  # noqa: ANN001
    """Walk up the DOM (max 8 levels) to find a card-like container.

    Looks for ``li``, ``tr``, ``article``, or a ``div`` whose visible text
    is between 50 and 900 characters.  Returns the container's text
    truncated to 180 chars, or empty string if no suitable container found.
    """
    _CARD_TAGS = {"li", "tr", "article"}
    n = node.parent
    for _ in range(8):
        if n is None:
            break
        tag = getattr(n, "tag", None)
        if tag in (None, "body", "html", "[document]"):
            break
        text = _norm_context_ws(n.text(separator=" ", strip=True))
        text_len = len(text)
        if tag in _CARD_TAGS and 20 < text_len < 900:
            return text[:180]
        if tag == "div" and 50 < text_len < 900:
            return text[:180]
        n = n.parent
    return ""


def extract_candidates(
    html: str, *, tree: LexborHTMLParser | None = None
) -> list[Candidate]:
    """Extract all interactive elements from HTML.

    Parses the HTML with selectolax (Lexbor) and iterates over interactive
    element selectors. Hidden, disabled, and ``input[type=hidden]``
    elements are excluded. Candidates are deduplicated by selector signature.

    Args:
        html: Raw HTML string. Ignored when *tree* is provided.
        tree: Optional pre-parsed ``LexborHTMLParser`` (e.g. from
            ``prune_html()``).  When supplied, *html* is not parsed again.

    Returns a list of ``Candidate`` objects with sequential IDs starting
    at 0.
    """
    if tree is None:
        tree = LexborHTMLParser(html)
    candidates: list[Candidate] = []
    seen_sigs: set[tuple[str, str, str]] = set()

    for css_sel in INTERACTIVE_SELECTORS:
        for node in tree.css(css_sel):
            tag = node.tag
            attrs = _attrs_to_str_map(node.attributes or {})

            # Skip input[type=hidden]
            if tag == "input" and attrs.get("type", "").lower() == "hidden":
                continue

            # Skip hidden or disabled elements
            if is_hidden(attrs) or is_disabled(attrs):
                continue

            # Infer label and build selector
            label = infer_label(tree, node, attrs)
            selector = build_selector(tag, attrs, text=label)

            # Deduplicate by selector signature
            sig = (
                selector.get("type", ""),
                selector.get("attribute", ""),
                selector.get("value", ""),
            )
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)

            # Build candidate with full context
            context = ""
            if tag in ("a", "button"):
                context = _pick_context_container(node)

            candidate = Candidate(
                id=len(candidates),
                tag=tag,
                text=label,
                selector=selector,
                attrs=attrs,
                label=label,
                parent_form=_get_parent_form(node),
                input_type=attrs.get("type", "") if tag == "input" else "",
                placeholder=attrs.get("placeholder", ""),
                checked="checked" in attrs,
                current_value=attrs.get("value", ""),
                options=_get_select_options(node) if tag == "select" else [],
                context=context,
            )
            candidates.append(candidate)

    return candidates
