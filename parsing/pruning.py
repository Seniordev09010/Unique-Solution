"""HTML pruning pipeline for token-efficient page representation.

Strips non-semantic content (scripts, styles, SVGs, comments) from HTML
while preserving all functional attributes needed for candidate extraction
and selector building.

Two-stage design:
    1. ``prune_html()`` -- removes tag subtrees and comments but keeps
       class/style/data-* attributes intact so that ``filtering.py`` can
       still detect hidden elements.
    2. ``strip_presentation_attrs()`` -- removes class, style, and data-*
       attributes (except ``data-testid``).  Called later by ``page_ir.py``
       on a *copy* of the tree, after candidate extraction is complete.
"""

from __future__ import annotations

from selectolax.lexbor import LexborHTMLParser

STRIP_TAGS = ["script", "style", "svg", "noscript", "iframe"]

# Attributes to preserve even when stripping presentation attrs.
# data-testid is kept because it is used in the selector priority chain.
_PRESERVE_DATA_ATTRS = {"data-testid"}


def prune_html(raw_html: str) -> LexborHTMLParser:
    """Parse and prune HTML, removing non-semantic tag subtrees and comments.

    Decomposes ``<script>``, ``<style>``, ``<svg>``, ``<noscript>``, and
    ``<iframe>`` tags entirely.  Removes all HTML comments.

    Class, style, and data-* attributes are **not** stripped here -- they
    are still needed by ``parsing.filtering`` to detect hidden elements.

    Returns:
        A ``LexborHTMLParser`` instance with unwanted tags and comments
        removed.
    """
    tree = LexborHTMLParser(raw_html)

    # 1. Remove entire tag subtrees via strip_tags
    tree.strip_tags(STRIP_TAGS)

    # 2. Remove HTML comment nodes (traverse and decompose)
    if tree.root is not None:
        to_remove = [
            node
            for node in tree.root.traverse(include_text=True)
            if getattr(node, "is_comment_node", False)
        ]
        for node in to_remove:
            node.decompose()

    return tree


def strip_presentation_attrs(tree: LexborHTMLParser) -> None:
    """Remove presentation-only attributes from all elements in *tree*.

    Strips ``class``, ``style``, and ``data-*`` attributes (except
    ``data-testid`` which is used in the selector priority chain).

    This function **mutates** the tree in place.  It should be called on
    a *clone* of the tree after candidate extraction so that filtering
    (which relies on class/style) is not affected.
    """
    if tree.root is None:
        return
    for node in tree.root.traverse(include_text=False):
        if not getattr(node, "is_element_node", True):
            continue
        attrs = node.attributes
        if not attrs:
            continue
        attrs_to_remove = [
            attr
            for attr in attrs
            if attr in ("class", "style")
            or (
                attr.startswith("data-") and attr not in _PRESERVE_DATA_ATTRS
            )
        ]
        for attr in attrs_to_remove:
            try:
                del node.attrs[attr]
            except (KeyError, TypeError):
                pass
