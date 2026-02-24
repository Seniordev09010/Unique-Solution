"""Label inference for interactive HTML elements."""

from __future__ import annotations

import re

from selectolax.lexbor import LexborHTMLParser


def _css_attr_escape(s: str) -> str:
    """Escape a string for use inside a CSS attribute selector [attr="..."]."""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _norm_ws(s: str) -> str:
    """Collapse whitespace runs into a single space and strip."""
    return re.sub(r"\s+", " ", (s or "")).strip()


def infer_label(
    tree: LexborHTMLParser, node, attrs: dict[str, str]  # noqa: ANN001
) -> str:
    """Infer a human-readable label for an element.

    Priority order:
    1. For ``a`` and ``button``: inner text (truncated to 120 chars)
    2. ``aria-label`` attribute
    3. ``placeholder`` attribute
    4. ``title`` attribute
    5. ``aria-labelledby`` reference (first ID, look up element text)
    6. Associated ``<label for="id">`` matching element's ``id``
    7. Parent ``<label>`` wrapper
    8. Empty string if nothing found
    """
    tag = node.tag

    # Buttons and links (including role=button/role=link): use inner text first
    role = attrs.get("role", "")
    if tag in ("a", "button") or role in ("button", "link"):
        t = _norm_ws(node.text(separator=" ", strip=True))
        if t:
            return t[:120]

    # Attribute-based labels
    for key in ("aria-label", "placeholder", "title"):
        if attrs.get(key):
            return _norm_ws(attrs[key])[:120]

    # aria-labelledby reference
    if attrs.get("aria-labelledby"):
        lid = attrs["aria-labelledby"].split()[0]
        lab = tree.css_first(f'[id="{_css_attr_escape(lid)}"]')
        if lab is not None:
            t = _norm_ws(lab.text(separator=" ", strip=True))
            if t:
                return t[:120]

    # Associated <label for="id">
    if attrs.get("id"):
        fid = _css_attr_escape(attrs["id"])
        lab = tree.css_first(f'label[for="{fid}"]')
        if lab is not None:
            t = _norm_ws(lab.text(separator=" ", strip=True))
            if t:
                return t[:120]

    # Parent <label> wrapper
    p = node.parent
    while p is not None:
        if getattr(p, "tag", None) == "label":
            t = _norm_ws(p.text(separator=" ", strip=True))
            if t:
                return t[:120]
            break
        p = p.parent

    return ""
