"""Phase 3: Code Knowledge Graph (CodeKG) builder using Tree-sitter.

Parses a Python codebase into symbols (modules, classes, functions, methods, constants), a
multi-file call graph (imports, aliases, ``self`` / ``super()``, typed locals, nested scopes,
decorators, inheritance), numeric literals and comparisons, and a reachability (dead-code) analysis.

Robustness rules:
* empty, comment-only, binary and ``SyntaxError`` files are skipped with a recorded reason;
* every graph traversal keeps a visited set, so cyclic / recursive call graphs always terminate.
"""
from __future__ import annotations

import ast
import hashlib
import math
import os
import re
import warnings
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import networkx as nx
from loguru import logger

from core.llm_client import detect_prompt_injection
from core.schemas import (
    CodeComparison,
    CodeEdge,
    CodeKGData,
    CodeLiteral,
    CodeSymbol,
    SkippedFile,
    SymbolKind,
)
from core.spec_graph import normalize_path

__all__ = [
    "CodeKG",
    "CodeKGBuilder",
    "get_parser",
    "iter_python_files",
]

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
EXCLUDED_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env", ".env", "node_modules", ".tox",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist", "site-packages", ".specguard",
        ".idea", ".vscode",
    }
)
TEST_DIRS = frozenset({"tests", "test"})
MAX_FILE_BYTES = 1_000_000
MAX_LITERALS = 500
CONSTANT_RE = re.compile(r"^_?[A-Z][A-Z0-9_]*$")

_NUMERIC = frozenset({"integer", "float"})
_SKIP_TYPES = frozenset(
    {"comment", "function_definition", "class_definition", "parameters", "lambda_parameters", "future_import_statement"}
)
_DEF_TYPES = frozenset({"function_definition", "class_definition", "decorated_definition"})
_IMPORT_TYPES = frozenset({"import_statement", "import_from_statement"})
_CMP_OPERATORS = frozenset({"<", "<=", ">", ">=", "==", "!=", "in", "not in", "is", "is not"})
_ENTRY_DECORATOR_LAST = frozenset(
    {
        "route", "get", "post", "put", "delete", "patch", "head", "options", "websocket", "command", "group",
        "task", "endpoint", "fixture", "on_event", "listener", "subscribe", "hook", "register", "receiver",
        "handler", "callback", "job", "cli", "entrypoint",
    }
)
_ENTRY_DECORATOR_FIRST = frozenset({"app", "router", "bp", "blueprint", "api", "click", "celery", "pytest"})


# --------------------------------------------------------------------------- #
# Tree-sitter parser
# --------------------------------------------------------------------------- #
_PARSER: Any = None


def get_parser() -> Any:
    """Return a cached Tree-sitter parser for Python (works with tree-sitter >= 0.20)."""
    global _PARSER
    if _PARSER is None:
        try:
            import tree_sitter_python as tspython
            from tree_sitter import Language, Parser
        except ImportError as exc:  # pragma: no cover - environment problem
            raise ImportError(
                "tree-sitter and tree-sitter-python are required: pip install tree-sitter tree-sitter-python"
            ) from exc
        language = Language(tspython.language())
        try:
            parser = Parser(language)
        except TypeError:  # pragma: no cover - old tree-sitter API
            parser = Parser()
            parser.set_language(language)
        _PARSER = parser
    return _PARSER


# --------------------------------------------------------------------------- #
# File discovery
# --------------------------------------------------------------------------- #
def _is_test_file(name: str) -> bool:
    return name == "conftest.py" or name.startswith("test_") or name.endswith("_test.py")


def iter_python_files(root: str | Path, include_tests: bool = False) -> list[Path]:
    """Sorted ``.py`` files under ``root`` (skipping caches, virtualenvs and, by default, tests)."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(Path(root)):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in EXCLUDED_DIRS and not d.endswith(".egg-info") and (include_tests or d not in TEST_DIRS)
        )
        for name in sorted(filenames):
            if name.endswith(".py") and (include_tests or not _is_test_file(name)):
                found.append(Path(dirpath) / name)
    return found


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _module_name(rel: str) -> str:
    stem = rel[:-3] if rel.endswith(".py") else rel
    parts = [p for p in stem.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _package_parts(rel: str) -> list[str]:
    return [p for p in rel.split("/") if p][:-1]


def _is_public_member(name: str) -> bool:
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__"))


def _key(node: Any) -> tuple[int, int]:
    return (node.start_byte, node.end_byte)


# --------------------------------------------------------------------------- #
# Per-file extraction structures
# --------------------------------------------------------------------------- #
@dataclass
class _Raw:
    calls: dict[str, None] = field(default_factory=dict)
    refs: dict[str, None] = field(default_factory=dict)
    locals_: set[str] = field(default_factory=set)
    local_types: dict[str, str] = field(default_factory=dict)
    local_from: dict[str, tuple[str, str, int]] = field(default_factory=dict)
    local_mod: dict[str, str] = field(default_factory=dict)
    class_qual: str | None = None
    decorator_names: list[str] = field(default_factory=list)
    base_names: list[str] = field(default_factory=list)
    parent_id: str | None = None
    owner_id: str | None = None


@dataclass
class _FileInfo:
    rel: str
    modname: str
    package_parts: list[str]
    module_id: str = ""
    top: dict[str, str] = field(default_factory=dict)
    by_qual: dict[str, str] = field(default_factory=dict)
    class_members: dict[str, dict[str, str]] = field(default_factory=dict)
    from_imports: dict[str, tuple[str, str, int]] = field(default_factory=dict)
    module_imports: dict[str, str] = field(default_factory=dict)
    wildcards: list[tuple[str, int]] = field(default_factory=list)
    all_names: list[str] = field(default_factory=list)


@dataclass
class _Analysis:
    raw: _Raw
    is_module: bool = False
    literals: list[CodeLiteral] = field(default_factory=list)
    comparisons: list[CodeComparison] = field(default_factory=list)
    name_map: dict[tuple[int, int], str] = field(default_factory=dict)
    str_keys: set[tuple[int, int]] = field(default_factory=set)
    seen: set[tuple[Any, ...]] = field(default_factory=set)

    def bind(self, name: str) -> None:
        if name and not self.is_module:
            self.raw.locals_.add(name)


# --------------------------------------------------------------------------- #
# Extractor: one Python file -> symbols
# --------------------------------------------------------------------------- #
class _Extractor:
    def __init__(self, rel: str, text: str, src: bytes, root: Any) -> None:
        self.rel = rel
        self.text = text
        self.src = src
        self.lines = text.split("\n")
        self.root = root
        self.info = _FileInfo(rel=rel, modname=_module_name(rel), package_parts=_package_parts(rel))
        self.symbols: list[CodeSymbol] = []
        self.raws: dict[str, _Raw] = {}
        self._ids: set[str] = set()

    # ---- small helpers ---------------------------------------------------- #
    def _t(self, node: Any) -> str:
        return self.src[node.start_byte : node.end_byte].decode("utf-8", "replace")

    def _clip(self, node: Any, limit: int = 80) -> str:
        text = re.sub(r"\s+", " ", self._t(node)).strip()
        return text if len(text) <= limit else text[: limit - 1] + "…"

    def _start(self, node: Any) -> int:
        return node.start_point[0] + 1

    def _end(self, node: Any) -> int:
        row, col = node.end_point[0], node.end_point[1]
        if col == 0 and row > node.start_point[0]:
            row -= 1
        return row + 1

    def _line_text(self, node: Any) -> str:
        row = node.start_point[0]
        if 0 <= row < len(self.lines):
            return self.lines[row].strip()[:160]
        return ""

    def _new_id(self, qual: str, line: int) -> str:
        base = f"{self.rel}::{qual}"
        if base not in self._ids:
            self._ids.add(base)
            return base
        candidate = f"{base}@L{line}"
        counter = 2
        while candidate in self._ids:
            candidate = f"{base}@L{line}#{counter}"
            counter += 1
        self._ids.add(candidate)
        return candidate

    def _identifiers(self, node: Any) -> list[str]:
        found: list[str] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == "identifier":
                found.append(self._t(current))
                continue
            stack.extend(reversed(current.named_children))
        return found

    def _dotted(self, node: Any) -> str | None:
        """Dotted name for ``a``, ``a.b.c`` or ``super().x``; ``None`` for anything dynamic."""
        if node is None:
            return None
        ty = node.type
        if ty == "identifier":
            return self._t(node)
        if ty == "attribute":
            obj = node.child_by_field_name("object")
            attr = node.child_by_field_name("attribute")
            if obj is None or attr is None:
                return None
            base = self._dotted(obj)
            return f"{base}.{self._t(attr)}" if base else None
        if ty == "call":
            fn = node.child_by_field_name("function")
            if fn is not None and fn.type == "identifier" and self._t(fn) == "super":
                return "super()"
        return None

    def _annotation(self, node: Any) -> str | None:
        if node is None:
            return None
        text = self._t(node).strip().strip("'\"")
        return text if re.fullmatch(r"[A-Za-z_][\w.]*", text) else None

    # ---- docstrings ------------------------------------------------------- #
    def _docstring_node(self, children: list[Any]) -> tuple[Any, Any] | None:
        for child in children:
            if child.type == "comment":
                continue
            if child.type == "expression_statement":
                kids = child.named_children
                if kids and kids[0].type == "string":
                    return child, kids[0]
            return None
        return None

    def _docstring_text(self, string_node: Any) -> str:
        raw = self._t(string_node)
        try:
            value = ast.literal_eval(raw)
            if isinstance(value, str):
                return value.strip()[:2000]
        except Exception:
            pass
        return raw.strip("\"' \n")[:2000]

    # ---- imports ---------------------------------------------------------- #
    def _record_import(
        self,
        node: Any,
        from_imports: dict[str, tuple[str, str, int]],
        module_imports: dict[str, str],
        wildcards: list[tuple[str, int]],
    ) -> None:
        if node.type == "import_statement":
            for item in node.children_by_field_name("name"):
                if item.type == "aliased_import":
                    name_node = item.child_by_field_name("name")
                    alias_node = item.child_by_field_name("alias")
                    if name_node is None:
                        continue
                    dotted = self._t(name_node)
                    alias = self._t(alias_node) if alias_node is not None else dotted.split(".")[0]
                    module_imports[alias] = dotted
                else:
                    dotted = self._t(item)
                    first = dotted.split(".")[0]
                    module_imports.setdefault(first, first)
            return
        module = node.child_by_field_name("module_name")
        level = 0
        dotted = ""
        if module is not None:
            text = self._t(module)
            if module.type == "relative_import":
                level = len(text) - len(text.lstrip("."))
                dotted = text.lstrip(".")
            else:
                dotted = text
        if any(child.type == "wildcard_import" for child in node.children):
            wildcards.append((dotted, level))
            return
        for item in node.children_by_field_name("name"):
            if item.type == "aliased_import":
                name_node = item.child_by_field_name("name")
                alias_node = item.child_by_field_name("alias")
                if name_node is None:
                    continue
                name = self._t(name_node)
                alias = self._t(alias_node) if alias_node is not None else name
            else:
                name = self._t(item)
                alias = name
            from_imports[alias] = (dotted, name, level)

    # ---- body analysis ---------------------------------------------------- #
    def _walk(self, roots: Iterable[Any], an: _Analysis) -> None:
        stack = list(reversed(list(roots)))
        while stack:
            node = stack.pop()
            ty = node.type
            if ty in _SKIP_TYPES:
                continue
            if ty in _IMPORT_TYPES:
                if an.is_module:
                    self._record_import(node, self.info.from_imports, self.info.module_imports, self.info.wildcards)
                else:
                    self._record_import(node, an.raw.local_from, an.raw.local_mod, [])
                continue
            if ty == "decorated_definition":
                stack.extend(c for c in reversed(node.named_children) if c.type == "decorator")
                continue
            if ty == "call":
                fn = node.child_by_field_name("function")
                args = node.child_by_field_name("arguments")
                name = self._dotted(fn)
                if name:
                    an.raw.calls.setdefault(name, None)
                elif fn is not None:
                    stack.append(fn)
                if args is not None:
                    stack.append(args)
                continue
            if ty == "attribute":
                name = self._dotted(node)
                if name:
                    an.raw.refs.setdefault(name, None)
                else:
                    obj = node.child_by_field_name("object")
                    if obj is not None:
                        stack.append(obj)
                continue
            if ty == "identifier":
                an.raw.refs.setdefault(self._t(node), None)
                continue
            if ty == "keyword_argument":
                value = node.child_by_field_name("value")
                if value is not None:
                    stack.append(value)
                continue
            if ty in ("assignment", "augmented_assignment"):
                self._on_assignment(node, an, stack)
                continue
            if ty == "comparison_operator":
                self._on_comparison(node, an)
                stack.extend(reversed(node.named_children))
                continue
            if ty in _NUMERIC or (ty == "unary_operator" and self._is_numeric_node(node)):
                self._on_number(node, an)
                continue
            if ty in ("true", "false"):
                self._add_literal(an, node, ty == "true")
                continue
            if ty == "string":
                if _key(node) in an.str_keys:
                    self._on_string(node, an)
                stack.extend(reversed(node.named_children))
                continue
            if ty in ("for_statement", "for_in_clause"):
                left = node.child_by_field_name("left")
                if left is not None:
                    for ident in self._identifiers(left):
                        an.bind(ident)
                kids = [c for c in node.named_children if left is None or _key(c) != _key(left)]
                stack.extend(reversed(kids))
                continue
            if ty == "as_pattern":
                alias = node.child_by_field_name("alias")
                if alias is not None:
                    for ident in self._identifiers(alias):
                        an.bind(ident)
                kids = [c for c in node.named_children if alias is None or _key(c) != _key(alias)]
                stack.extend(reversed(kids))
                continue
            if ty == "named_expression":
                name_node = node.child_by_field_name("name")
                value = node.child_by_field_name("value")
                if name_node is not None:
                    an.bind(self._t(name_node))
                if value is not None:
                    stack.append(value)
                continue
            stack.extend(reversed(node.named_children))

    def _on_assignment(self, node: Any, an: _Analysis, stack: list[Any]) -> None:
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is not None:
            if left.type == "identifier":
                lname = self._t(left)
                an.bind(lname)
                annotation = self._annotation(node.child_by_field_name("type"))
                if annotation:
                    self._note_type(an.raw, lname, annotation)
                if right is not None:
                    if right.type in _NUMERIC or right.type in ("true", "false") or self._is_numeric_node(right):
                        an.name_map[_key(right)] = lname
                    elif right.type == "call":
                        func = self._dotted(right.child_by_field_name("function"))
                        if func:
                            self._note_type(an.raw, lname, func)
            elif left.type in ("pattern_list", "tuple_pattern", "list_pattern"):
                for ident in self._identifiers(left):
                    an.bind(ident)
            else:
                dotted = self._dotted(left)
                if dotted and right is not None and self._is_numeric_node(right):
                    an.name_map[_key(right)] = dotted
                stack.append(left)
        if right is not None:
            stack.append(right)

    @staticmethod
    def _note_type(raw: _Raw, name: str, type_text: str) -> None:
        existing = raw.local_types.get(name)
        if existing is None:
            raw.local_types[name] = type_text
        elif existing != type_text:
            raw.local_types[name] = ""  # ambiguous: more than one type assigned

    def _is_numeric_node(self, node: Any) -> bool:
        if node.type in _NUMERIC or node.type in ("true", "false"):
            return True
        if node.type == "unary_operator":
            arg = node.child_by_field_name("argument")
            return arg is not None and arg.type in _NUMERIC and self._t(node).lstrip().startswith("-")
        return False

    def _on_comparison(self, node: Any, an: _Analysis) -> None:
        previous = None
        operators: list[str] = []
        for child in node.children:
            if child.is_named:
                if child.type == "comment":
                    continue
                if previous is not None and operators:
                    operator = " ".join(operators)
                    if operator in _CMP_OPERATORS and len(an.comparisons) < MAX_LITERALS:
                        an.comparisons.append(
                            CodeComparison(
                                left=self._clip(previous),
                                operator=operator,
                                right=self._clip(child),
                                line=self._start(child),
                            )
                        )
                        self._name_pair(previous, child, an)
                previous = child
                operators = []
            else:
                operators.append(child.type)

    def _name_pair(self, first: Any, second: Any, an: _Analysis) -> None:
        for literal, other in ((first, second), (second, first)):
            if self._is_numeric_node(literal) and not self._is_numeric_node(other):
                an.name_map.setdefault(_key(literal), self._clip(other, 60))
            if literal.type == "string" and other.type != "string":
                an.str_keys.add(_key(literal))
                an.name_map.setdefault(_key(literal), self._clip(other, 60))

    def _on_number(self, node: Any, an: _Analysis) -> None:
        try:
            value = ast.literal_eval(self._t(node).strip())
        except Exception:
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        if isinstance(value, float) and not math.isfinite(value):
            return
        self._add_literal(an, node, value)

    def _on_string(self, node: Any, an: _Analysis) -> None:
        try:
            value = ast.literal_eval(self._t(node).strip())
        except Exception:
            return
        if isinstance(value, str) and len(value) <= 60:
            self._add_literal(an, node, value)

    def _add_literal(self, an: _Analysis, node: Any, value: Any) -> None:
        if len(an.literals) >= MAX_LITERALS:
            return
        name = an.name_map.get(_key(node))
        line = self._start(node)
        marker = (name, repr(value), line)
        if marker in an.seen:
            return
        an.seen.add(marker)
        an.literals.append(CodeLiteral(name=name, value=value, line=line, context=self._line_text(node)))

    # ---- parameters -------------------------------------------------------- #
    def _params(self, fnode: Any) -> tuple[list[str], dict[str, str], list[tuple[str, Any]]]:
        names: list[str] = []
        types: dict[str, str] = {}
        defaults: list[tuple[str, Any]] = []
        params = fnode.child_by_field_name("parameters")
        if params is None:
            return names, types, defaults
        for param in params.named_children:
            ty = param.type
            if ty == "identifier":
                names.append(self._t(param))
            elif ty == "typed_parameter":
                first = next((c for c in param.named_children if c.type != "type"), None)
                idents = self._identifiers(first) if first is not None else []
                annotation = self._annotation(param.child_by_field_name("type"))
                if idents:
                    names.append(idents[0])
                    if annotation:
                        types[idents[0]] = annotation
            elif ty in ("list_splat_pattern", "dictionary_splat_pattern"):
                names.extend(self._identifiers(param))
            elif ty in ("default_parameter", "typed_default_parameter"):
                name_node = param.child_by_field_name("name")
                value = param.child_by_field_name("value")
                if name_node is None:
                    continue
                pname = self._t(name_node)
                names.append(pname)
                if ty == "typed_default_parameter":
                    annotation = self._annotation(param.child_by_field_name("type"))
                    if annotation:
                        types[pname] = annotation
                if value is not None:
                    defaults.append((pname, value))
        return names, types, defaults

    # ---- definitions ------------------------------------------------------- #
    def _find_defs(self, nodes: Iterable[Any]) -> Iterator[Any]:
        stack = list(reversed(list(nodes)))
        while stack:
            node = stack.pop()
            if node.type in _DEF_TYPES:
                yield node
                continue
            stack.extend(reversed(node.named_children))

    @staticmethod
    def _unwrap(node: Any) -> tuple[list[Any], Any]:
        if node.type == "decorated_definition":
            decorators = [c for c in node.named_children if c.type == "decorator"]
            return decorators, node.child_by_field_name("definition")
        return [], node

    def _decorator_name(self, decorator: Any) -> str | None:
        kids = [c for c in decorator.named_children if c.type != "comment"]
        if not kids:
            return None
        expr = kids[0]
        if expr.type == "call":
            return self._dotted(expr.child_by_field_name("function"))
        return self._dotted(expr)

    def _collect(
        self,
        nodes: Iterable[Any],
        scope: str,
        in_class: bool,
        class_qual: str | None,
        owner_id: str,
        parent_id: str,
    ) -> None:
        for dnode in self._find_defs(nodes):
            decorators, target = self._unwrap(dnode)
            if target is None or target.type not in ("function_definition", "class_definition"):
                continue
            name_node = target.child_by_field_name("name")
            if name_node is None:
                continue
            name = self._t(name_node)
            qual = f"{scope}.{name}" if scope else name
            dec_texts = [self._t(d).lstrip("@").strip()[:200] for d in decorators]
            dec_names = [n for n in (self._decorator_name(d) for d in decorators) if n]
            if in_class and dec_names:
                owner_raw = self.raws.get(owner_id)
                if owner_raw is not None:
                    for dec_name in dec_names:
                        owner_raw.calls.setdefault(dec_name, None)
            if target.type == "function_definition":
                self._make_function(dnode, target, dec_texts, dec_names, scope, qual, in_class, class_qual, owner_id, parent_id)
            else:
                self._make_class(dnode, target, dec_texts, dec_names, scope, qual, owner_id, parent_id)

    def _make_function(
        self,
        outer: Any,
        target: Any,
        dec_texts: list[str],
        dec_names: list[str],
        scope: str,
        qual: str,
        in_class: bool,
        class_qual: str | None,
        owner_id: str,
        parent_id: str,
    ) -> None:
        name = self._t(target.child_by_field_name("name"))
        body = target.child_by_field_name("body")
        body_children = list(body.named_children) if body is not None else []
        doc_pair = self._docstring_node(body_children)
        docstring = self._docstring_text(doc_pair[1]) if doc_pair else None

        names, types, defaults = self._params(target)
        raw = _Raw(class_qual=class_qual, parent_id=parent_id, owner_id=owner_id, decorator_names=dec_names)
        raw.locals_.update(names)
        for pname, annotation in types.items():
            raw.local_types[pname] = annotation
        an = _Analysis(raw=raw)
        roots: list[Any] = []
        for pname, value in defaults:
            an.name_map[_key(value)] = pname
            roots.append(value)
        for child in body_children:
            if doc_pair is not None and _key(child) == _key(doc_pair[0]):
                continue
            roots.append(child)
        self._walk(roots, an)

        params_node = target.child_by_field_name("parameters")
        params_text = re.sub(r"\s+", " ", self._t(params_node)) if params_node is not None else "()"
        ret_node = target.child_by_field_name("return_type")
        ret_text = f" -> {self._clip(ret_node, 60)}" if ret_node is not None else ""
        is_async = any(child.type == "async" for child in target.children)
        signature = f"{'async ' if is_async else ''}def {name}{params_text}{ret_text}"[:300]

        sid = self._new_id(qual, self._start(outer))
        symbol = CodeSymbol(
            id=sid,
            name=name,
            qualname=qual,
            kind=SymbolKind.METHOD if in_class else SymbolKind.FUNCTION,
            file=self.rel,
            start_line=self._start(outer),
            end_line=self._end(outer),
            source=self._t(outer),
            signature=signature,
            docstring=docstring,
            decorators=dec_texts,
            parent_class=class_qual if in_class else None,
            calls=list(raw.calls),
            literals=an.literals,
            comparisons=an.comparisons,
        )
        self.symbols.append(symbol)
        self.raws[sid] = raw
        self.info.by_qual[qual] = sid
        if in_class and class_qual is not None:
            self.info.class_members.setdefault(class_qual, {})[name] = sid
        elif not scope:
            self.info.top[name] = sid
        self._collect(body_children, qual, False, raw.class_qual, sid, sid)

    def _make_class(
        self,
        outer: Any,
        target: Any,
        dec_texts: list[str],
        dec_names: list[str],
        scope: str,
        qual: str,
        owner_id: str,
        parent_id: str,
    ) -> None:
        name = self._t(target.child_by_field_name("name"))
        body = target.child_by_field_name("body")
        body_children = list(body.named_children) if body is not None else []
        doc_pair = self._docstring_node(body_children)
        docstring = self._docstring_text(doc_pair[1]) if doc_pair else None
        bases: list[str] = []
        superclasses = target.child_by_field_name("superclasses")
        if superclasses is not None:
            for child in superclasses.named_children:
                if child.type in ("identifier", "attribute"):
                    dotted = self._dotted(child)
                    if dotted:
                        bases.append(dotted)
        sid = self._new_id(qual, self._start(outer))
        raw = _Raw(parent_id=parent_id, owner_id=owner_id, decorator_names=dec_names, base_names=list(bases))
        symbol = CodeSymbol(
            id=sid,
            name=name,
            qualname=qual,
            kind=SymbolKind.CLASS,
            file=self.rel,
            start_line=self._start(outer),
            end_line=self._end(outer),
            source=self._t(outer),
            signature=f"class {name}({', '.join(bases)})" if bases else f"class {name}",
            docstring=docstring,
            decorators=dec_texts,
            bases=bases,
        )
        self.symbols.append(symbol)
        self.raws[sid] = raw
        self.info.by_qual[qual] = sid
        if not scope:
            self.info.top[name] = sid
        self.info.class_members.setdefault(qual, {})
        for child in body_children:
            self._class_constant(child, qual, sid)
        self._collect(body_children, qual, True, qual, owner_id, sid)

    def _class_constant(self, node: Any, class_qual: str, class_id: str) -> None:
        assignment = self._simple_assignment(node)
        if assignment is None:
            return
        name, right = assignment
        if CONSTANT_RE.match(name):
            sid = self._make_constant(name, f"{class_qual}.{name}", node, right, class_qual, class_id)
            self.info.class_members.setdefault(class_qual, {})[name] = sid

    def _simple_assignment(self, node: Any) -> tuple[str, Any] | None:
        if node.type != "expression_statement":
            return None
        kids = node.named_children
        if not kids or kids[0].type != "assignment":
            return None
        left = kids[0].child_by_field_name("left")
        right = kids[0].child_by_field_name("right")
        if left is None or right is None or left.type != "identifier":
            return None
        return self._t(left), right

    def _make_constant(
        self, name: str, qual: str, stmt: Any, right: Any, parent_class: str | None, parent_id: str
    ) -> str:
        sid = self._new_id(qual, self._start(stmt))
        raw = _Raw(parent_id=parent_id, owner_id=parent_id)
        an = _Analysis(raw=raw)
        an.name_map[_key(right)] = name
        if right.type == "string":
            an.str_keys.add(_key(right))
        self._walk([right], an)
        symbol = CodeSymbol(
            id=sid,
            name=name,
            qualname=qual,
            kind=SymbolKind.CONSTANT,
            file=self.rel,
            start_line=self._start(stmt),
            end_line=self._end(stmt),
            source=self._t(stmt)[:500],
            signature=f"{name} = ...",
            parent_class=parent_class,
            calls=list(raw.calls),
            literals=an.literals[:50],
            comparisons=an.comparisons[:50],
        )
        self.symbols.append(symbol)
        self.raws[sid] = raw
        self.info.by_qual[qual] = sid
        if parent_class is None:
            self.info.top[name] = sid
        return sid

    def _string_list(self, node: Any) -> list[str]:
        try:
            value = ast.literal_eval(self._t(node))
        except Exception:
            return []
        return [v for v in value if isinstance(v, str)] if isinstance(value, (list, tuple)) else []

    # ---- entry point -------------------------------------------------------- #
    def run(self) -> None:
        children = list(self.root.named_children)
        module_id = f"{self.rel}::<module>"
        self._ids.add(module_id)
        self.info.module_id = module_id
        module_raw = _Raw()
        self.raws[module_id] = module_raw

        doc_pair = self._docstring_node(children)
        docstring = self._docstring_text(doc_pair[1]) if doc_pair else None
        walk_roots = [c for c in children if not (doc_pair is not None and _key(c) == _key(doc_pair[0]))]
        an = _Analysis(raw=module_raw, is_module=True)
        self._walk(walk_roots, an)

        for node in children:
            assignment = self._simple_assignment(node)
            if assignment is None:
                continue
            name, right = assignment
            if name == "__all__":
                self.info.all_names = self._string_list(right)
            elif CONSTANT_RE.match(name):
                self._make_constant(name, name, node, right, None, module_id)

        self._collect(children, "", False, None, module_id, module_id)

        stem = Path(self.rel).stem
        mod_name = Path(self.rel).parent.name if stem == "__init__" and Path(self.rel).parent.name else stem
        self.symbols.append(
            CodeSymbol(
                id=module_id,
                name=mod_name,
                qualname="<module>",
                kind=SymbolKind.MODULE,
                file=self.rel,
                start_line=1,
                end_line=max(1, len(self.lines)),
                source="",
                signature="",
                docstring=docstring,
                calls=list(module_raw.calls),
                literals=an.literals,
                comparisons=an.comparisons,
            )
        )
        for symbol in self.symbols:  # decorator calls may have been added after a symbol was created
            symbol.calls = list(self.raws[symbol.id].calls)


# --------------------------------------------------------------------------- #
# Linker: resolve names across files, build edges, compute reachability
# --------------------------------------------------------------------------- #
Binding = tuple[str, Any]


class _Linker:
    def __init__(self, infos: dict[str, _FileInfo], symbols: dict[str, CodeSymbol], raws: dict[str, _Raw]) -> None:
        self.infos = infos
        self.symbols = symbols
        self.raws = raws
        self.modules: dict[str, _FileInfo] = {}
        for rel in sorted(infos):
            if infos[rel].modname:
                self.modules.setdefault(infos[rel].modname, infos[rel])
        self._mro_cache: dict[str, list[str]] = {}
        self._bases_cache: dict[str, list[str]] = {}
        self.edges: dict[tuple[str, str, str], None] = {}

    def edge(self, source: str, target: str, relation: str) -> None:
        if source == target and relation != "CALLS":
            return
        self.edges.setdefault((source, target, relation), None)

    # ---- module lookup ------------------------------------------------------ #
    def find_module(self, dotted: str, from_fi: _FileInfo, level: int = 0) -> _FileInfo | None:
        if level > 0:
            parts = list(from_fi.package_parts)
            up = level - 1
            if up > len(parts):
                return None
            if up:
                parts = parts[: len(parts) - up]
            if dotted:
                parts += dotted.split(".")
            return self.modules.get(".".join(parts))
        if not dotted:
            return None
        exact = self.modules.get(dotted)
        if exact is not None:
            return exact
        suffix = "." + dotted
        candidates = [fi for name, fi in self.modules.items() if name.endswith(suffix)]
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            same_dir = [fi for fi in candidates if fi.package_parts == from_fi.package_parts]
            if len(same_dir) == 1:
                return same_dir[0]
        return None

    # ---- bindings ------------------------------------------------------------ #
    def _file_binding(self, fi: _FileInfo, name: str, seen: set[tuple[str, str]] | None = None) -> Binding | None:
        if seen is None:
            seen = set()
        marker = (fi.rel, name)
        if marker in seen:
            return None
        seen.add(marker)
        if name in fi.top:
            return ("sym", fi.top[name])
        if name in fi.from_imports:
            return self._from_import_binding(fi, fi.from_imports[name], seen)
        if name in fi.module_imports:
            return self._module_binding(fi, fi.module_imports[name])
        for dotted, level in fi.wildcards:
            target = self.find_module(dotted, fi, level)
            if target is not None and target is not fi:
                found = self._file_binding(target, name, seen)
                if found is not None and found[0] == "sym":
                    return found
        return None

    def _from_import_binding(
        self, fi: _FileInfo, spec: tuple[str, str, int], seen: set[tuple[str, str]]
    ) -> Binding | None:
        dotted, name, level = spec
        target = self.find_module(dotted, fi, level)
        if target is not None:
            found = self._file_binding(target, name, seen)
            if found is not None:
                return found
        sub = ".".join(p for p in (dotted, name) if p)
        submodule = self.find_module(sub, fi, level)
        if submodule is not None:
            return ("mod", submodule)
        return ("pkg", sub) if level == 0 else None

    def _module_binding(self, fi: _FileInfo, dotted: str) -> Binding:
        module = self.find_module(dotted, fi)
        return ("mod", module) if module is not None else ("pkg", dotted)

    def _scope_binding(self, fi: _FileInfo, sym: CodeSymbol, name: str) -> Binding | None:
        if sym.qualname == "<module>":
            return None
        parts = sym.qualname.split(".")
        for i in range(len(parts), 0, -1):
            prefix = ".".join(parts[:i])
            owner = fi.by_qual.get(prefix)
            if owner is None or self.symbols[owner].kind not in (SymbolKind.FUNCTION, SymbolKind.METHOD):
                continue
            candidate = fi.by_qual.get(f"{prefix}.{name}")
            if candidate is not None and self.symbols[candidate].kind in (SymbolKind.FUNCTION, SymbolKind.CLASS):
                return ("sym", candidate)
        return None

    def _step(self, binding: Binding, part: str, fi: _FileInfo) -> Binding | None:
        kind, value = binding
        if kind == "mod":
            found = self._file_binding(value, part)
            if found is not None:
                return found
            submodule = self.modules.get(f"{value.modname}.{part}")
            return ("mod", submodule) if submodule is not None else None
        if kind == "pkg":
            dotted = f"{value}.{part}"
            module = self.find_module(dotted, fi)
            return ("mod", module) if module is not None else ("pkg", dotted)
        if kind == "inst":
            class_id = value
        elif kind == "sym" and self.symbols[value].kind == SymbolKind.CLASS:
            class_id = value
        else:
            return None
        member = self.member_of(class_id, part)
        return ("sym", member) if member else None

    def resolve_binding(self, fi: _FileInfo, raw: _Raw | None, sym: CodeSymbol | None, text: str) -> Binding | None:
        if not text:
            return None
        if text.startswith("super()."):
            rest = text[len("super().") :]
            if raw is None or raw.class_qual is None or "." in rest:
                return None
            class_id = fi.by_qual.get(raw.class_qual)
            if class_id is None:
                return None
            for base in self.mro(class_id)[1:]:
                member = self._member_in_class(base, rest)
                if member:
                    return ("sym", member)
            return None
        parts = text.split(".")
        first, rest_parts = parts[0], parts[1:]
        binding: Binding | None = None
        if raw is not None:
            if first in ("self", "cls") and raw.class_qual is not None:
                class_id = fi.by_qual.get(raw.class_qual)
                if class_id is not None:
                    binding = ("inst", class_id)
            if binding is None and sym is not None:
                binding = self._scope_binding(fi, sym, first)
            if binding is None and first in raw.local_from:
                binding = self._from_import_binding(fi, raw.local_from[first], set())
            if binding is None and first in raw.local_mod:
                binding = self._module_binding(fi, raw.local_mod[first])
            if binding is None and raw.local_types.get(first):
                typed = self.resolve_binding(fi, None, None, raw.local_types[first])
                if typed is not None and typed[0] == "sym" and self.symbols[typed[1]].kind == SymbolKind.CLASS:
                    binding = ("inst", typed[1])
            if binding is None and first in raw.locals_:
                return None  # shadowed by a parameter / local variable we cannot type
        if binding is None:
            binding = self._file_binding(fi, first)
        for part in rest_parts:
            if binding is None:
                return None
            binding = self._step(binding, part, fi)
        return binding

    def resolve_call(self, fi: _FileInfo, raw: _Raw | None, sym: CodeSymbol | None, text: str) -> list[str]:
        binding = self.resolve_binding(fi, raw, sym, text)
        if binding is None or binding[0] != "sym":
            return []
        target = binding[1]
        kind = self.symbols[target].kind
        if kind == SymbolKind.CLASS:
            result = [target]
            init = self.member_of(target, "__init__")
            if init:
                result.append(init)
            return result
        if kind in (SymbolKind.FUNCTION, SymbolKind.METHOD):
            return [target]
        return []

    # ---- classes -------------------------------------------------------------- #
    def bases(self, class_id: str) -> list[str]:
        if class_id in self._bases_cache:
            return self._bases_cache[class_id]
        self._bases_cache[class_id] = []  # re-entrancy guard for pathological hierarchies
        sym = self.symbols[class_id]
        fi = self.infos[sym.file]
        out: list[str] = []
        for text in self.raws[class_id].base_names:
            binding = self.resolve_binding(fi, None, None, text)
            if (
                binding is not None
                and binding[0] == "sym"
                and self.symbols[binding[1]].kind == SymbolKind.CLASS
                and binding[1] != class_id
                and binding[1] not in out
            ):
                out.append(binding[1])
        self._bases_cache[class_id] = out
        return out

    def mro(self, class_id: str) -> list[str]:
        if class_id in self._mro_cache:
            return self._mro_cache[class_id]
        order: list[str] = []
        seen: set[str] = set()
        stack = [class_id]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            order.append(current)
            stack.extend(reversed(self.bases(current)))
        self._mro_cache[class_id] = order
        return order

    def _member_in_class(self, class_id: str, name: str) -> str | None:
        sym = self.symbols[class_id]
        return self.infos[sym.file].class_members.get(sym.qualname, {}).get(name)

    def member_of(self, class_id: str, name: str) -> str | None:
        for current in self.mro(class_id):
            found = self._member_in_class(current, name)
            if found:
                return found
        return None

    # ---- linking ---------------------------------------------------------------- #
    def link(self, public_api_is_entry: bool, entry_points: Iterable[str]) -> list[CodeEdge]:
        for class_id, sym in self.symbols.items():
            if sym.kind != SymbolKind.CLASS:
                continue
            for base in self.bases(class_id):
                self.edge(class_id, base, "INHERITS")
            members = self.infos[sym.file].class_members.get(sym.qualname, {})
            for name, method_id in members.items():
                if self.symbols[method_id].kind != SymbolKind.METHOD:
                    continue
                for base in self.mro(class_id)[1:]:
                    base_method = self._member_in_class(base, name)
                    if base_method and self.symbols[base_method].kind == SymbolKind.METHOD:
                        self.edge(method_id, base_method, "OVERRIDES")
                        break

        for sid, sym in self.symbols.items():
            raw = self.raws[sid]
            fi = self.infos[sym.file]
            if raw.parent_id:
                self.edge(raw.parent_id, sid, "DEFINES")
            resolved: list[str] = []
            for text in raw.calls:
                for target in self.resolve_call(fi, raw, sym, text):
                    if target not in resolved:
                        resolved.append(target)
                    self.edge(sid, target, "CALLS")
            sym.resolved_calls = resolved
            called = set(resolved)
            for text in raw.refs:
                binding = self.resolve_binding(fi, raw, sym, text)
                if binding is None or binding[0] != "sym":
                    continue
                target = binding[1]
                if target == sid or target in called:
                    continue
                kind = self.symbols[target].kind
                if kind == SymbolKind.CONSTANT:
                    self.edge(sid, target, "USES_CONSTANT")
                elif kind in (SymbolKind.FUNCTION, SymbolKind.METHOD, SymbolKind.CLASS):
                    self.edge(sid, target, "REFERENCES")
            if raw.decorator_names and raw.owner_id in self.symbols:
                owner_sym = self.symbols[raw.owner_id]
                owner_raw = self.raws[raw.owner_id]
                owner_fi = self.infos[owner_sym.file]
                for name in raw.decorator_names:
                    for target in self.resolve_call(owner_fi, owner_raw, owner_sym, name):
                        if self.symbols[target].kind in (SymbolKind.FUNCTION, SymbolKind.METHOD):
                            self.edge(target, sid, "DECORATES")

        self._import_edges()
        self._mark_reachability(public_api_is_entry, entry_points)
        return [CodeEdge(source=s, target=t, relation=r) for (s, t, r) in self.edges]

    def _import_edges(self) -> None:
        for fi in self.infos.values():
            targets: list[_FileInfo] = []

            def add(module: _FileInfo | None) -> None:
                if module is not None and module is not fi and module not in targets:
                    targets.append(module)

            for dotted, name, level in fi.from_imports.values():
                module = self.find_module(dotted, fi, level)
                if module is None:
                    module = self.find_module(".".join(p for p in (dotted, name) if p), fi, level)
                add(module)
            for dotted in fi.module_imports.values():
                add(self.find_module(dotted, fi))
            for dotted, level in fi.wildcards:
                add(self.find_module(dotted, fi, level))
            for module in targets:
                self.edge(fi.module_id, module.module_id, "IMPORTS")

    @staticmethod
    def _is_entry_decorator(name: str) -> bool:
        parts = name.lower().split(".")
        return parts[-1] in _ENTRY_DECORATOR_LAST or parts[0] in _ENTRY_DECORATOR_FIRST

    def _mark_reachability(self, public_api_is_entry: bool, entry_points: Iterable[str]) -> None:
        explicit = {e for e in entry_points}
        roots: set[str] = set()
        for sid, sym in self.symbols.items():
            raw = self.raws[sid]
            if sym.kind == SymbolKind.MODULE:
                roots.add(sid)
                continue
            is_top = raw.parent_id is not None and self.symbols.get(raw.parent_id) is not None and (
                self.symbols[raw.parent_id].kind == SymbolKind.MODULE
            )
            if explicit and (sid in explicit or sym.qualname in explicit or sym.name in explicit):
                roots.add(sid)
            if any(self._is_entry_decorator(n) for n in raw.decorator_names):
                roots.add(sid)
            if is_top and sym.kind == SymbolKind.FUNCTION and sym.name == "main":
                roots.add(sid)
            if public_api_is_entry and is_top and sym.kind in (SymbolKind.FUNCTION, SymbolKind.CLASS):
                if _is_public_member(sym.name):
                    roots.add(sid)
        for fi in self.infos.values():
            for name in fi.all_names:
                if name in fi.top:
                    roots.add(fi.top[name])

        adjacency: dict[str, list[str]] = {}
        for source, target, relation in self.edges:
            if relation in ("CALLS", "REFERENCES", "USES_CONSTANT", "INHERITS"):
                adjacency.setdefault(source, []).append(target)
            elif relation == "DEFINES":
                src_kind = self.symbols[source].kind
                if src_kind in (SymbolKind.FUNCTION, SymbolKind.METHOD):
                    adjacency.setdefault(source, []).append(target)
                elif src_kind == SymbolKind.CLASS and _is_public_member(self.symbols[target].name):
                    adjacency.setdefault(source, []).append(target)
            elif relation == "OVERRIDES":
                adjacency.setdefault(target, []).append(source)

        reached: set[str] = set()
        queue = deque(sorted(roots))
        while queue:
            current = queue.popleft()
            if current in reached:
                continue
            reached.add(current)
            for nxt in adjacency.get(current, ()):
                if nxt not in reached:
                    queue.append(nxt)
        for sid, sym in self.symbols.items():
            if sym.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD, SymbolKind.CLASS):
                sym.reachable = sid in reached
            else:
                sym.reachable = True


# --------------------------------------------------------------------------- #
# CodeKG
# --------------------------------------------------------------------------- #
class CodeKG:
    """Code knowledge graph: symbols plus typed edges (CALLS, DEFINES, IMPORTS, INHERITS, ...)."""

    def __init__(
        self,
        root: str = "",
        symbols: Iterable[CodeSymbol] = (),
        edges: Iterable[CodeEdge] = (),
        skipped_files: Iterable[SkippedFile] = (),
        file_hashes: dict[str, str] | None = None,
    ) -> None:
        self.root = root
        self._symbols: dict[str, CodeSymbol] = {s.id: s for s in symbols}
        self._edges: list[CodeEdge] = [e for e in edges if e.source in self._symbols and e.target in self._symbols]
        self.skipped_files: list[SkippedFile] = list(skipped_files)
        self.file_hashes: dict[str, str] = dict(file_hashes or {})
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._rebuild()

    def _rebuild(self) -> None:
        graph = nx.MultiDiGraph()
        for sym in self._symbols.values():
            graph.add_node(
                sym.id,
                kind=sym.kind.value,
                label=sym.qualname,
                file=sym.file,
                start_line=sym.start_line,
                end_line=sym.end_line,
                reachable=sym.reachable,
            )
        for edge in self._edges:
            graph.add_edge(edge.source, edge.target, key=edge.relation, relation=edge.relation)
        self.graph = graph

    # ---- lookup --------------------------------------------------------------- #
    @property
    def symbols(self) -> list[CodeSymbol]:
        return list(self._symbols.values())

    @property
    def edges(self) -> list[CodeEdge]:
        return list(self._edges)

    def __len__(self) -> int:
        return len(self._symbols)

    def __contains__(self, symbol_id: object) -> bool:
        return symbol_id in self._symbols

    def get(self, symbol_id: str) -> CodeSymbol:
        try:
            return self._symbols[symbol_id]
        except KeyError as exc:
            raise KeyError(f"Unknown symbol id {symbol_id!r}") from exc

    def files(self) -> list[str]:
        return sorted({s.file for s in self._symbols.values()})

    def by_file(self, file: str) -> list[CodeSymbol]:
        target = normalize_path(file)
        return [s for s in self._symbols.values() if s.file == target]

    def find(self, name: str) -> list[CodeSymbol]:
        return [s for s in self._symbols.values() if name in (s.id, s.qualname, s.name)]

    def _of_kind(self, *kinds: SymbolKind) -> list[CodeSymbol]:
        return [s for s in self._symbols.values() if s.kind in kinds]

    def functions(self) -> list[CodeSymbol]:
        return self._of_kind(SymbolKind.FUNCTION, SymbolKind.METHOD)

    def classes(self) -> list[CodeSymbol]:
        return self._of_kind(SymbolKind.CLASS)

    def constants(self) -> list[CodeSymbol]:
        return self._of_kind(SymbolKind.CONSTANT)

    def methods_of(self, class_id: str) -> list[CodeSymbol]:
        cls = self.get(class_id)
        return [
            s
            for s in self._symbols.values()
            if s.kind == SymbolKind.METHOD and s.file == cls.file and s.parent_class == cls.qualname
        ]

    # ---- inheritance ------------------------------------------------------------ #
    def _out(self, node: str, relation: str) -> list[str]:
        return [e.target for e in self._edges if e.source == node and e.relation == relation]

    def mro(self, class_id: str) -> list[str]:
        """Depth-first, left-to-right linearisation of a class and its bases (cycle-safe)."""
        self.get(class_id)
        order: list[str] = []
        seen: set[str] = set()
        stack = [class_id]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            order.append(current)
            stack.extend(reversed(self._out(current, "INHERITS")))
        return order

    def overrides_of(self, method_id: str) -> list[str]:
        return self._out(method_id, "OVERRIDES")

    # ---- traversal (every loop keeps a visited set, so cycles cannot hang) ------- #
    def _adjacent(self, node: str, relations: set[str] | None, direction: str) -> list[str]:
        out: list[str] = []
        if direction in ("out", "both"):
            for _, target, data in self.graph.out_edges(node, data=True):
                if relations is None or data["relation"] in relations:
                    out.append(target)
        if direction in ("in", "both"):
            for source, _, data in self.graph.in_edges(node, data=True):
                if relations is None or data["relation"] in relations:
                    out.append(source)
        return out

    def neighborhood(
        self,
        seeds: Iterable[str],
        hops: int = 2,
        relations: Iterable[str] | None = None,
        direction: str = "both",
    ) -> dict[str, int]:
        """Breadth-first expansion from ``seeds``; returns ``{symbol_id: distance}`` (seeds at 0)."""
        wanted = set(relations) if relations is not None else None
        distance: dict[str, int] = {}
        queue: deque[str] = deque()
        for seed in seeds:
            if seed in self._symbols and seed not in distance:
                distance[seed] = 0
                queue.append(seed)
        while queue:
            current = queue.popleft()
            if distance[current] >= hops:
                continue
            for nxt in self._adjacent(current, wanted, direction):
                if nxt not in distance:
                    distance[nxt] = distance[current] + 1
                    queue.append(nxt)
        return distance

    def callees(self, symbol_id: str, hops: int = 1) -> dict[str, int]:
        reach = self.neighborhood([symbol_id], hops, {"CALLS"}, "out")
        reach.pop(symbol_id, None)
        return reach

    def callers(self, symbol_id: str, hops: int = 1) -> dict[str, int]:
        reach = self.neighborhood([symbol_id], hops, {"CALLS"}, "in")
        reach.pop(symbol_id, None)
        return reach

    def _call_digraph(self) -> nx.DiGraph:
        digraph = nx.DiGraph()
        digraph.add_nodes_from(self._symbols)
        digraph.add_edges_from((e.source, e.target) for e in self._edges if e.relation == "CALLS")
        return digraph

    def find_cycles(self) -> list[list[str]]:
        """Mutual recursion groups and self-recursive functions in the call graph."""
        digraph = self._call_digraph()
        cycles = [sorted(c) for c in nx.strongly_connected_components(digraph) if len(c) > 1]
        cycles.extend([node] for node in digraph.nodes if digraph.has_edge(node, node))
        return sorted(cycles)

    def shortest_call_path(self, source: str, target: str) -> list[str] | None:
        try:
            return nx.shortest_path(self._call_digraph(), source, target)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    # ---- reachability ------------------------------------------------------------- #
    def dead_symbols(self) -> list[str]:
        return sorted(
            s.id
            for s in self._symbols.values()
            if s.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD, SymbolKind.CLASS) and not s.reachable
        )

    def live_symbols(self) -> list[str]:
        return sorted(
            s.id
            for s in self._symbols.values()
            if s.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD, SymbolKind.CLASS) and s.reachable
        )

    # ---- staleness and safety ------------------------------------------------------- #
    def stale_files(self, current_hashes: dict[str, str]) -> dict[str, list[str]]:
        """Compare stored file hashes with ``current_hashes`` (used to invalidate vector indexes)."""
        old = set(self.file_hashes)
        new = set(current_hashes)
        return {
            "added": sorted(new - old),
            "removed": sorted(old - new),
            "modified": sorted(f for f in old & new if self.file_hashes[f] != current_hashes[f]),
        }

    def suspicious_text(self) -> dict[str, list[str]]:
        """Symbols whose docstring or comments look like prompt-injection attempts."""
        flagged: dict[str, list[str]] = {}
        for sym in self._symbols.values():
            parts = [sym.docstring or ""] + re.findall(r"#[^\n]*", sym.source)
            flags = detect_prompt_injection("\n".join(parts))
            if flags:
                flagged[sym.id] = flags
        return flagged

    # ---- stats and serialisation ------------------------------------------------------ #
    def stats(self) -> dict[str, int]:
        kinds = Counter(s.kind for s in self._symbols.values())
        relations = Counter(e.relation for e in self._edges)
        return {
            "files": len(self.files()),
            "symbols": len(self._symbols),
            "modules": kinds[SymbolKind.MODULE],
            "classes": kinds[SymbolKind.CLASS],
            "functions": kinds[SymbolKind.FUNCTION],
            "methods": kinds[SymbolKind.METHOD],
            "constants": kinds[SymbolKind.CONSTANT],
            "edges": len(self._edges),
            "calls": relations["CALLS"],
            "skipped_files": len(self.skipped_files),
            "cycles": len(self.find_cycles()),
            "dead": len(self.dead_symbols()),
        }

    def to_data(self) -> CodeKGData:
        return CodeKGData(
            root=self.root,
            symbols=self.symbols,
            edges=self.edges,
            skipped_files=self.skipped_files,
            file_hashes=self.file_hashes,
        )

    @classmethod
    def from_data(cls, data: CodeKGData) -> "CodeKG":
        return cls(data.root, data.symbols, data.edges, data.skipped_files, data.file_hashes)

    def to_json(self) -> str:
        return self.to_data().model_dump_json(indent=2)

    @classmethod
    def from_json(cls, payload: str) -> "CodeKG":
        return cls.from_data(CodeKGData.model_validate_json(payload))


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
class CodeKGBuilder:
    """Builds a :class:`CodeKG` from a directory, a single file, or in-memory sources.

    ``public_api_is_entry`` treats public top-level functions/classes as entry points (default). Set it to
    ``False`` for strict dead-code analysis, where only module-level code, ``__all__``, ``main``, decorated
    endpoints and ``entry_points`` count as roots.
    """

    def __init__(
        self,
        include_tests: bool = False,
        public_api_is_entry: bool = True,
        entry_points: Iterable[str] = (),
    ) -> None:
        self.include_tests = include_tests
        self.public_api_is_entry = public_api_is_entry
        self.entry_points = tuple(entry_points)

    @staticmethod
    def file_hash(data: bytes) -> str:
        return _sha(data)

    @staticmethod
    def current_hashes(root: str | Path, include_tests: bool = False) -> dict[str, str]:
        base = Path(root)
        hashes: dict[str, str] = {}
        for path in iter_python_files(base, include_tests):
            try:
                hashes[normalize_path(os.path.relpath(path, base))] = _sha(path.read_bytes())
            except OSError:
                continue
        return hashes

    @staticmethod
    def _prepare(data: bytes) -> tuple[str | None, str | None]:
        if len(data) > MAX_FILE_BYTES:
            return None, f"file too large ({len(data)} bytes)"
        if b"\x00" in data:
            return None, "binary file (NUL bytes)"
        text: str | None = None
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return None, "undecodable file"
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            return None, "empty file"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                module = ast.parse(text)
        except SyntaxError as exc:
            return None, f"syntax error (line {exc.lineno}): {exc.msg}"
        except (ValueError, RecursionError, MemoryError) as exc:
            return None, f"unparseable: {exc}"
        if not module.body:
            return None, "no code (comments only)"
        return text, None

    def build_from_sources(self, sources: dict[str, str | bytes], root: str = "") -> CodeKG:
        normalized: dict[str, bytes] = {}
        for name, data in sources.items():
            normalized[normalize_path(name)] = data.encode("utf-8") if isinstance(data, str) else bytes(data)

        symbols: list[CodeSymbol] = []
        raws: dict[str, _Raw] = {}
        infos: dict[str, _FileInfo] = {}
        skipped: list[SkippedFile] = []
        hashes: dict[str, str] = {}
        parser = None
        for rel in sorted(normalized):
            data = normalized[rel]
            hashes[rel] = _sha(data)
            text, reason = self._prepare(data)
            if text is None:
                skipped.append(SkippedFile(file=rel, reason=reason or "skipped"))
                logger.debug("Skipping {}: {}", rel, reason)
                continue
            if parser is None:
                parser = get_parser()
            try:
                src = text.encode("utf-8")
                tree = parser.parse(src)
                extractor = _Extractor(rel, text, src, tree.root_node)
                extractor.run()
            except ImportError:
                raise
            except Exception as exc:
                logger.warning("Extraction failed for {}: {}", rel, exc)
                skipped.append(SkippedFile(file=rel, reason=f"extraction failed: {exc}"))
                continue
            symbols.extend(extractor.symbols)
            raws.update(extractor.raws)
            infos[rel] = extractor.info

        symbols.sort(key=lambda s: (s.file, s.start_line, 0 if s.kind == SymbolKind.MODULE else 1, s.qualname))
        symbol_map = {s.id: s for s in symbols}
        linker = _Linker(infos, symbol_map, raws)
        edges = linker.link(self.public_api_is_entry, self.entry_points)
        return CodeKG(root, symbols, edges, skipped, hashes)

    def build(self, root: str | Path) -> CodeKG:
        path = Path(root)
        if path.is_file():
            files, base = [path], path.parent
        elif path.is_dir():
            files, base = iter_python_files(path, self.include_tests), path
        else:
            raise FileNotFoundError(f"Code root not found: {root}")
        sources: dict[str, bytes] = {}
        unreadable: list[SkippedFile] = []
        for file in files:
            rel = normalize_path(os.path.relpath(file, base))
            try:
                sources[rel] = file.read_bytes()
            except OSError as exc:
                unreadable.append(SkippedFile(file=rel, reason=f"unreadable: {exc}"))
        kg = self.build_from_sources(sources, root=normalize_path(str(path)))
        kg.skipped_files.extend(unreadable)
        return kg
