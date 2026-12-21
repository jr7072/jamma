"""GBNF grammar generation for constrained decoding (``format`` requests).

Shared by both the /api/generate and /api/chat routes: each attaches a grammar
when a client requests structured output (``format: "json"`` or a JSON schema).
No FastAPI dependency, so the logic stays unit-testable without the app.

Two quirks of llama.cpp's GBNF parser (both verified live against a server): a
rule body must stay on the single line after ``::=``, and any rule name
containing an underscore breaks parsing entirely.
"""

import re
from typing import Any, Dict, List

# JSON GBNF grammar (from the llama.cpp project's grammars/json.gbnf), sent
# as `grammar` so constrained models return valid JSON when format: "json"
JSON_GBNF = r"""root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) # escapes
  )* "\"" ws

# NOTE: the GBNF parser (llama.cpp) rejects a rule body split across
# multiple lines — the body must stay on the single line after `::=`,
# as in the official json.gbnf's object/array/string rules. Don't reformat.
number ::=
  ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws

# Optional space: by convention, applied after literal chars when allowed
ws ::= | " " | "\n" [ \t]{0,20}
"""


class SchemaError(ValueError):
    """Raised when a request JSON schema cannot be converted to GBNF."""


# Shared primitive rule bodies. Single-line, as the parser requires (see
# module docstring).
_GBNF_STRING_BODY = r'["] ([^"\\] | ["\\"] [\\bfnrt/])* ["] ws'
_GBNF_NUMBER_BODY = r'"-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)? ws'
_GBNF_WS_BODY = r'| " " | "\n" [ \t]{0,20}'


def _gbnf_literal(value: str) -> str:
    """GBNF source for a string literal that matches the exact text of value.

    In GBNF the quotes of "abc" delimit the literal (it matches `abc`); to
    match a literal quote character it must be escaped: "\\" matches `"`.
    """
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _gbnf_quoted(value: str) -> str:
    """GBNF source matching a JSON-quoted copy of value, e.g. `"greeting"`."""
    return '\\"' + _gbnf_literal(value) + '\\"'


def _safe_name(key: str) -> str:
    """Rule-name fragment from a JSON key: letters and digits only.

    GBNF identifiers allow underscores, but llama.cpp's parser rejects any
    rule name containing one (verified live), so non-alphanumerics are
    dropped. A leading digit gets a letter prefix.
    """
    name = re.sub(r"[^A-Za-z0-9]", "", key)
    if not name or name[0].isdigit():
        name = "k" + name
    return name


class _GrammarBuilder:
    """Collects GBNF rules, deduping shared primitive rules."""

    def __init__(self) -> None:
        self._names: set = set()
        self.rules: List[str] = []

    def _fresh(self, base: str) -> str:
        # collision suffix is a bare digit: underscores in rule names break
        # llama.cpp's GBNF parser (verified live)
        name, i = base, 2
        while name in self._names:
            i += 1
            name = f"{base}{i}"
        self._names.add(name)
        return name

    def _shared(self, name: str, body: str) -> str:
        if name not in self._names:
            self._names.add(name)
            self.rules.append(f"{name} ::= {body}")
        return name

    def string(self) -> str:
        return self._shared("string", _GBNF_STRING_BODY)

    def number(self) -> str:
        return self._shared("number", _GBNF_NUMBER_BODY)

    def boolean(self) -> str:
        return self._shared("boolean", '("true" | "false")')

    def object_body(self, schema: Dict[str, Any], path: str) -> str:
        if schema.get("type", "object") not in (None, "object"):
            raise SchemaError(f"{path}: only object schemas are supported in v1")
        props = schema.get("properties")
        if not isinstance(props, dict) or not props:
            raise SchemaError(f"{path}: object schemas need non-empty 'properties'")
        required = schema.get("required") or []
        for key in required:
            if key not in props:
                raise SchemaError(
                    f"{path}: required property '{key}' is missing from properties"
                )
        optional = [k for k in props if k not in required]

        def pair(key: str) -> str:
            return f'"{_gbnf_quoted(key)}" ":" ws ' + self.value(
                key, props[key], f"{path}.{key}"
            )

        # A JSON object is a comma-separated list of key/value pairs. The body
        # always starts from a guaranteed head key (required[0] if any, else the
        # first key), so the leading `","` of each later pair is well-formed.
        if required:
            head, rest_required, rest_optional = required[0], required[1:], optional
        else:
            head, rest_required, rest_optional = optional[0], [], optional[1:]

        parts = [pair(head)]
        parts += [f'("," ws {pair(key)})' for key in rest_required]
        # optional keys are `(...)?` (zero-or-one), NOT `(...)*`: a JSON key must
        # appear at most once, and `*` lets the model repeat the key until the
        # object is truncated (verified live: the 7B model looped on an optional
        # key and produced invalid JSON with `*`)
        parts += [f'("," ws {pair(key)})?' for key in rest_optional]
        return '"{" ws ' + " ".join(parts) + ' "}" ws'

    def value(self, key: str, pschema: Dict[str, Any], path: str) -> str:
        """Return a GBNF rule name matching the property schema."""
        if not isinstance(pschema, dict):
            raise SchemaError(f"{path}: property schemas must be objects")
        ptype = pschema.get("type")
        if ptype is None:
            if "enum" in pschema:
                ptype = "string"
            elif "properties" in pschema:
                ptype = "object"
            else:
                raise SchemaError(f"{path}: missing 'type'")

        if ptype == "string":
            if "enum" in pschema:
                values = pschema["enum"]
                if (
                    not isinstance(values, list)
                    or not values
                    or not all(isinstance(v, str) for v in values)
                ):
                    raise SchemaError(
                        f"{path}: enum must be a non-empty list of strings"
                    )
                name = self._fresh("enum" + _safe_name(key))
                # Parenthesized alternation: llama.cpp's GBNF parser rejects a
                # rule whose body is a bare top-level `"a" | "b"` (empirically
                # verified); nesting the choice in a group parses fine. Values
                # are JSON-quoted in the output, hence the escaped literals.
                options = " | ".join(f'"{_gbnf_quoted(v)}"' for v in values)
                self.rules.append(f"{name} ::= ({options})")
                return name
            return self.string()
        if ptype in ("integer", "number"):
            return self.number()
        if ptype == "boolean":
            return self.boolean()
        if ptype == "object":
            name = self._fresh("obj" + _safe_name(key))
            self.rules.append(f"{name} ::= {self.object_body(pschema, path)}")
            return name
        if ptype == "array":
            items = pschema.get("items")
            if not isinstance(items, dict):
                raise SchemaError(f"{path}: arrays need an 'items' schema")
            item_type = items.get("type")
            if item_type == "string":
                inner = self.string()
            elif item_type in ("integer", "number"):
                inner = self.number()
            elif item_type == "boolean":
                inner = self.boolean()
            else:
                raise SchemaError(
                    f"{path}: arrays of {item_type!r} are not supported in v1 "
                    f"(primitives only)"
                )
            name = self._fresh("arr" + _safe_name(key))
            self.rules.append(f'{name} ::= "[" ws ({inner} ("," ws {inner})*)? "]" ws')
            return name
        raise SchemaError(f"{path}: unsupported type {ptype!r}")


def schema_to_gbnf(schema: Dict[str, Any]) -> str:
    """Convert a JSON schema (v1 subset) into a GBNF grammar.

    Supported: top-level object with ``properties``/``required``; string
    (including enum), integer, number, boolean; nested objects; arrays of
    primitives. Anything else raises :class:`SchemaError`.
    """
    if not isinstance(schema, dict):
        raise SchemaError("format schema must be a JSON schema object")
    builder = _GrammarBuilder()
    rules = [f"root ::= {builder.object_body(schema, 'schema')}"]
    rules.extend(builder.rules)
    rules.append(f"ws ::= {_GBNF_WS_BODY}")
    return "\n".join(rules) + "\n"
