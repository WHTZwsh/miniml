from __future__ import annotations

import itertools
import operator
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional


class Style:
    _enabled = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None

    @classmethod
    def set(cls, on: bool) -> None:
        cls._enabled = on

    @classmethod
    def _paint(cls, text: str, code: str) -> str:
        if not cls._enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    @classmethod
    def bold(cls, t: str) -> str: return cls._paint(t, "1")
    @classmethod
    def dim(cls, t: str) -> str: return cls._paint(t, "2")
    @classmethod
    def red(cls, t: str) -> str: return cls._paint(t, "31")
    @classmethod
    def green(cls, t: str) -> str: return cls._paint(t, "32")
    @classmethod
    def yellow(cls, t: str) -> str: return cls._paint(t, "33")
    @classmethod
    def cyan(cls, t: str) -> str: return cls._paint(t, "36")
    @classmethod
    def magenta(cls, t: str) -> str: return cls._paint(t, "35")


class MiniMLError(Exception):
    kind = "error"

    def __init__(self, msg: str, pos: Optional[tuple[int, int]] = None):
        super().__init__(msg)
        self.msg = msg
        self.pos = pos

    def __str__(self) -> str:
        if self.pos is None:
            return f"{self.kind}: {self.msg}"
        return f"{self.kind} at {self.pos[0]}:{self.pos[1]}: {self.msg}"


class LexError(MiniMLError):
    kind = "lex error"


class ParseError(MiniMLError):
    kind = "parse error"


class TypeInferenceError(MiniMLError):
    kind = "type error"


class EvalError(MiniMLError):
    kind = "runtime error"


KEYWORDS = {
    "let", "rec", "in", "fn", "if", "then", "else", "true", "false",
    "match", "with", "when", "type",
}
TWO_CHAR_OPS = ("->", "==", "!=", "<=", ">=", "&&", "||", "::")
ONE_CHAR_OPS = set("+-*/<>=(),[];|")


@dataclass(slots=True)
class Token:
    kind: str
    value: Any
    pos: tuple[int, int]


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    i, n = 0, len(source)
    line, col = 1, 1

    def is_ident_start(ch: str) -> bool:
        return ch.isascii() and (ch.isalpha() or ch == "_")

    def is_ident_char(ch: str) -> bool:
        return ch.isascii() and (ch.isalnum() or ch in "_'")

    while i < n:
        c = source[i]
        if c in " \t\r":
            i += 1
            col += 1
        elif c == "\n":
            i += 1
            line += 1
            col = 1
        elif c == "#":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
        elif c.isascii() and c.isdigit():
            j = i
            while j < n and source[j].isascii() and source[j].isdigit():
                j += 1
            tokens.append(Token("INT", int(source[i:j]), (line, col)))
            col += j - i
            i = j
        elif is_ident_start(c):
            j = i
            while j < n and is_ident_char(source[j]):
                j += 1
            word = source[i:j]
            kind = "KW" if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, (line, col)))
            col += j - i
            i = j
        elif source[i:i + 2] in TWO_CHAR_OPS:
            tokens.append(Token("OP", source[i:i + 2], (line, col)))
            i += 2
            col += 2
        elif c in ONE_CHAR_OPS:
            tokens.append(Token("OP", c, (line, col)))
            i += 1
            col += 1
        else:
            raise LexError(f"unexpected character {c!r}", (line, col))

    tokens.append(Token("EOF", None, (line, col)))
    return tokens


Pos = tuple[int, int]


@dataclass(slots=True)
class IntLit:
    value: int
    pos: Pos


@dataclass(slots=True)
class BoolLit:
    value: bool
    pos: Pos


@dataclass(slots=True)
class Var:
    name: str
    pos: Pos


@dataclass(slots=True)
class BinOp:
    op: str
    left: Expr
    right: Expr
    pos: Pos


@dataclass(slots=True)
class Fun:
    param: str
    body: Expr
    pos: Pos


@dataclass(slots=True)
class App:
    fn: Expr
    arg: Expr
    pos: Pos


@dataclass(slots=True)
class If:
    cond: Expr
    then_: Expr
    else_: Expr
    pos: Pos


@dataclass(slots=True)
class Let:
    name: str
    value: Expr
    body: Expr
    rec_: bool
    pos: Pos


@dataclass(slots=True)
class LetPat:
    pat: Pattern
    value: Expr
    body: Expr
    pos: Pos


@dataclass(slots=True)
class TupleLit:
    elements: tuple[Expr, ...]
    pos: Pos


@dataclass(slots=True)
class ListLit:
    elements: tuple[Expr, ...]
    pos: Pos


@dataclass(slots=True)
class Match:
    scrutinee: Expr
    branches: tuple[Branch, ...]
    pos: Pos


@dataclass(slots=True)
class Branch:
    pat: Pattern
    guard: Optional[Expr]
    body: Expr
    pos: Pos


@dataclass(slots=True)
class PatWild:
    pos: Pos


@dataclass(slots=True)
class PatVar:
    name: str
    pos: Pos


@dataclass(slots=True)
class PatInt:
    value: int
    pos: Pos


@dataclass(slots=True)
class PatBool:
    value: bool
    pos: Pos


@dataclass(slots=True)
class PatTuple:
    elements: tuple[Pattern, ...]
    pos: Pos


@dataclass(slots=True)
class PatNil:
    pos: Pos


@dataclass(slots=True)
class PatCons:
    head: Pattern
    tail: Pattern
    pos: Pos


@dataclass(slots=True)
class PatCon:
    name: str
    args: tuple[Pattern, ...]
    pos: Pos


@dataclass(slots=True)
class TyExpr:
    name: str
    args: tuple[TyExpr, ...]
    pos: Pos


@dataclass(slots=True)
class ConDecl:
    name: str
    fields: tuple[TyExpr, ...]
    pos: Pos


@dataclass(slots=True)
class TypeDecl:
    name: str
    params: tuple[str, ...]
    constructors: tuple[ConDecl, ...]
    pos: Pos


@dataclass(slots=True)
class TopLet:
    name: str
    value: Expr
    rec_: bool
    pos: Pos


Expr = (
    IntLit | BoolLit | Var | BinOp | Fun | App | If | Let | LetPat | TupleLit
    | ListLit | Match
)
Pattern = PatWild | PatVar | PatInt | PatBool | PatTuple | PatNil | PatCons | PatCon
Stmt = Expr | TopLet | TypeDecl


def _describe(tok: Token) -> str:
    if tok.kind == "EOF":
        return "end of input"
    return f"'{tok.value}'"


class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.i = 0
        self.fresh_idx = itertools.count(1)

    def peek(self) -> Token:
        return self.tokens[self.i]

    def advance(self) -> Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def check(self, kind: str, value: Any = None) -> bool:
        tok = self.peek()
        return tok.kind == kind and (value is None or tok.value == value)

    def match(self, kind: str, value: Any = None) -> Optional[Token]:
        if self.check(kind, value):
            return self.advance()
        return None

    def expect(self, kind: str, value: Any = None, what: Optional[str] = None) -> Token:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        want = what or (value if value is not None else kind)
        raise ParseError(f"expected {want!r}, found {_describe(tok)}", tok.pos)

    def _expect_eof(self, stmt: Stmt) -> Stmt:
        if self.peek().kind != "EOF":
            tok = self.peek()
            raise ParseError(f"unexpected {_describe(tok)}", tok.pos)
        return stmt

    def parse_toplevel(self) -> Stmt:
        if self.check("KW", "type"):
            return self._expect_eof(self.parse_type_decl())
        if self.check("KW", "let"):
            save = self.i
            try:
                return self._expect_eof(self._parse_top_let())
            except ParseError:
                self.i = save
        return self._expect_eof(self.parse_expr())

    def _parse_top_let(self) -> Stmt:
        start = self.expect("KW", "let")
        rec_ = self.match("KW", "rec") is not None
        if not self.check("IDENT"):
            raise ParseError("expected identifier after 'let'", self.peek().pos)
        name_tok = self.advance()
        self.expect("OP", "=")
        value = self.parse_expr()
        if self.match("KW", "in"):
            body = self.parse_expr()
            return Let(name_tok.value, value, body, rec_, start.pos)
        return TopLet(name_tok.value, value, rec_, start.pos)

    def parse_expr(self) -> Expr:
        if self.check("KW", "let"):
            return self.parse_let()
        if self.check("KW", "if"):
            return self.parse_if()
        if self.check("KW", "fn"):
            return self.parse_fn()
        if self.check("KW", "match"):
            return self.parse_match()
        return self.parse_or()

    def parse_let(self) -> Expr:
        start = self.expect("KW", "let")
        rec_ = self.match("KW", "rec") is not None
        if rec_:
            name_tok = self.expect("IDENT", what="identifier")
            self.expect("OP", "=")
            value = self.parse_expr()
            self.expect("KW", "in")
            body = self.parse_expr()
            return Let(name_tok.value, value, body, True, start.pos)
        pat = self.parse_pattern()
        self.expect("OP", "=")
        value = self.parse_expr()
        self.expect("KW", "in")
        body = self.parse_expr()
        if isinstance(pat, PatVar):
            return Let(pat.name, value, body, False, start.pos)
        return LetPat(pat, value, body, start.pos)

    def parse_if(self) -> Expr:
        start = self.expect("KW", "if")
        cond = self.parse_expr()
        self.expect("KW", "then")
        then_ = self.parse_expr()
        self.expect("KW", "else")
        else_ = self.parse_expr()
        return If(cond, then_, else_, start.pos)

    def parse_fn(self) -> Expr:
        start = self.expect("KW", "fn")
        params: list[Any] = []
        while True:
            tok = self.peek()
            if tok.kind == "IDENT":
                self.advance()
                params.append(tok.value)
            elif tok.kind == "OP" and tok.value in ("(", "["):
                params.append(self.parse_pattern_atom())
            else:
                break
        if not params:
            raise ParseError("expected a parameter name after 'fn'", self.peek().pos)
        self.expect("OP", "->")
        body = self.parse_expr()
        for p in reversed(params):
            if isinstance(p, str):
                body = Fun(p, body, start.pos)
            elif isinstance(p, PatVar):
                body = Fun(p.name, body, start.pos)
            else:
                name = f"__arg{next(self.fresh_idx)}"
                body = Fun(name, LetPat(p, Var(name, start.pos), body, start.pos), start.pos)
        return body

    def parse_match(self) -> Expr:
        start = self.expect("KW", "match")
        scrutinee = self.parse_expr()
        self.expect("KW", "with")
        branches: list[Branch] = []
        self.match("OP", "|")
        while True:
            pat = self.parse_pattern()
            guard = None
            if self.match("KW", "when"):
                guard = self.parse_expr()
            self.expect("OP", "->")
            body = self.parse_expr()
            branches.append(Branch(pat, guard, body, pat.pos))
            if self.match("OP", "|"):
                continue
            break
        return Match(scrutinee, tuple(branches), start.pos)

    def parse_pattern(self) -> Pattern:
        pat = self.parse_pattern_atom()
        if self.match("OP", "::"):
            tail = self.parse_pattern()
            return PatCons(pat, tail, pat.pos)
        return pat

    def _pattern_atom_start(self) -> bool:
        tok = self.peek()
        if tok.kind in ("INT", "IDENT"):
            return True
        if tok.kind == "KW" and tok.value in ("true", "false"):
            return True
        if tok.kind == "OP" and tok.value in ("(", "["):
            return True
        return False

    def parse_pattern_atom(self) -> Pattern:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return PatInt(tok.value, tok.pos)
        if tok.kind == "KW" and tok.value in ("true", "false"):
            self.advance()
            return PatBool(tok.value == "true", tok.pos)
        if tok.kind == "IDENT":
            if tok.value == "_":
                self.advance()
                return PatWild(tok.pos)
            if tok.value[:1].isupper():
                self.advance()
                args: list[Pattern] = []
                while self._pattern_atom_start():
                    args.append(self.parse_pattern_atom())
                return PatCon(tok.value, tuple(args), tok.pos)
            self.advance()
            return PatVar(tok.value, tok.pos)
        if tok.kind == "OP" and tok.value == "(":
            self.advance()
            first = self.parse_pattern()
            if self.match("OP", ","):
                elements = [first]
                while True:
                    elements.append(self.parse_pattern())
                    if self.match("OP", ","):
                        continue
                    break
                self.expect("OP", ")")
                return PatTuple(tuple(elements), tok.pos)
            self.expect("OP", ")")
            return first
        if tok.kind == "OP" and tok.value == "[":
            self.advance()
            elements: list[Pattern] = []
            if not self.check("OP", "]"):
                while True:
                    elements.append(self.parse_pattern())
                    if self.match("OP", ","):
                        if self.check("OP", "]"):
                            break
                        continue
                    break
            self.expect("OP", "]")
            pat: Pattern = PatNil(tok.pos)
            for e in reversed(elements):
                pat = PatCons(e, pat, e.pos)
            return pat
        raise ParseError(f"unexpected {_describe(tok)}", tok.pos)

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value == "||":
                self.advance()
                left = BinOp("||", left, self.parse_and(), tok.pos)
            else:
                return left

    def parse_and(self) -> Expr:
        left = self.parse_cmp()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value == "&&":
                self.advance()
                left = BinOp("&&", left, self.parse_cmp(), tok.pos)
            else:
                return left

    def parse_cmp(self) -> Expr:
        left = self.parse_add()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("==", "!=", "<", ">", "<=", ">="):
                self.advance()
                left = BinOp(tok.value, left, self.parse_add(), tok.pos)
            else:
                return left

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("+", "-"):
                self.advance()
                left = BinOp(tok.value, left, self.parse_mul(), tok.pos)
            else:
                return left

    def parse_mul(self) -> Expr:
        left = self.parse_app()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("*", "/"):
                self.advance()
                left = BinOp(tok.value, left, self.parse_app(), tok.pos)
            else:
                return left

    def parse_app(self) -> Expr:
        left = self.parse_atom()
        while self._atom_start():
            arg = self.parse_atom()
            left = App(left, arg, left.pos)
        return left

    def _atom_start(self) -> bool:
        tok = self.peek()
        if tok.kind in ("INT", "IDENT"):
            return True
        if tok.kind == "KW" and tok.value in ("true", "false"):
            return True
        if tok.kind == "OP" and tok.value in ("(", "["):
            return True
        return False

    def parse_atom(self) -> Expr:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return IntLit(tok.value, tok.pos)
        if tok.kind == "KW" and tok.value in ("true", "false"):
            self.advance()
            return BoolLit(tok.value == "true", tok.pos)
        if tok.kind == "IDENT":
            self.advance()
            return Var(tok.value, tok.pos)
        if tok.kind == "OP" and tok.value == "(":
            self.advance()
            first = self.parse_expr()
            if self.match("OP", ","):
                elements = [first]
                while True:
                    elements.append(self.parse_expr())
                    if self.match("OP", ","):
                        continue
                    break
                self.expect("OP", ")")
                return TupleLit(tuple(elements), tok.pos)
            self.expect("OP", ")")
            return first
        if tok.kind == "OP" and tok.value == "[":
            self.advance()
            elements = []
            if not self.check("OP", "]"):
                while True:
                    elements.append(self.parse_expr())
                    if self.match("OP", ","):
                        if self.check("OP", "]"):
                            break
                        continue
                    break
            self.expect("OP", "]")
            return ListLit(tuple(elements), tok.pos)
        raise ParseError(f"unexpected {_describe(tok)}", tok.pos)

    def parse_type_decl(self) -> TypeDecl:
        start = self.expect("KW", "type")
        name_tok = self.expect("IDENT", what="type name")
        params: list[str] = []
        while self.check("IDENT"):
            params.append(self.advance().value)
        self.expect("OP", "=")
        constructors: list[ConDecl] = []
        self.match("OP", "|")
        while True:
            cname = self.expect("IDENT", what="constructor name")
            if not cname.value[:1].isupper():
                raise ParseError(
                    "constructor name must start with an uppercase letter", cname.pos
                )
            fields: list[TyExpr] = []
            while self._type_atom_start():
                fields.append(self.parse_type_atom())
            constructors.append(ConDecl(cname.value, tuple(fields), cname.pos))
            if self.match("OP", "|"):
                continue
            break
        return TypeDecl(name_tok.value, tuple(params), tuple(constructors), start.pos)

    def _type_atom_start(self) -> bool:
        tok = self.peek()
        return tok.kind == "IDENT" or (tok.kind == "OP" and tok.value in ("(", "["))

    def parse_type_atom(self) -> TyExpr:
        tok = self.peek()
        if tok.kind == "IDENT":
            self.advance()
            return TyExpr(tok.value, (), tok.pos)
        if tok.kind == "OP" and tok.value == "(":
            self.advance()
            t = self.parse_type()
            if self.match("OP", ","):
                elements = [t]
                while True:
                    elements.append(self.parse_type())
                    if self.match("OP", ","):
                        continue
                    break
                self.expect("OP", ")")
                return TyExpr("__tuple", tuple(elements), tok.pos)
            self.expect("OP", ")")
            return t
        if tok.kind == "OP" and tok.value == "[":
            self.advance()
            t = self.parse_type()
            self.expect("OP", "]")
            return TyExpr("__list", (t,), tok.pos)
        raise ParseError(f"expected a type, found {_describe(tok)}", tok.pos)

    def parse_type_app(self) -> TyExpr:
        t = self.parse_type_atom()
        while self._type_atom_start():
            arg = self.parse_type_atom()
            t = TyExpr(t.name, t.args + (arg,), t.pos)
        return t

    def parse_type(self) -> TyExpr:
        t = self.parse_type_app()
        if self.match("OP", "->"):
            return TyExpr("__fun", (t, self.parse_type()), t.pos)
        return t


_type_ids = itertools.count(1)


class Type:
    __slots__ = ()


class TVar(Type):
    __slots__ = ("id", "instance")

    def __init__(self, id_: int):
        self.id = id_
        self.instance: Optional[Type] = None


class TCon(Type):
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name


class TFun(Type):
    __slots__ = ("arg", "ret")

    def __init__(self, arg: Type, ret: Type):
        self.arg = arg
        self.ret = ret


class TTuple(Type):
    __slots__ = ("elements",)

    def __init__(self, elements: tuple[Type, ...]):
        self.elements = elements


class TList(Type):
    __slots__ = ("elem",)

    def __init__(self, elem: Type):
        self.elem = elem


class TData(Type):
    __slots__ = ("name", "args")

    def __init__(self, name: str, args: tuple[Type, ...]):
        self.name = name
        self.args = args


INT = TCon("int")
BOOL = TCon("bool")


def fresh_var() -> TVar:
    return TVar(next(_type_ids))


def prune(t: Type) -> Type:
    while isinstance(t, TVar) and t.instance is not None:
        t = t.instance
    return t


def occurs(var: TVar, t: Type) -> bool:
    t = prune(t)
    if t is var:
        return True
    if isinstance(t, TFun):
        return occurs(var, t.arg) or occurs(var, t.ret)
    if isinstance(t, TTuple):
        return any(occurs(var, e) for e in t.elements)
    if isinstance(t, TList):
        return occurs(var, t.elem)
    if isinstance(t, TData):
        return any(occurs(var, a) for a in t.args)
    return False


def format_type(t: Type) -> str:
    names: dict[int, str] = {}
    letters = "abcdefghijklmnopqrstuvwxyz"

    def name_of(tv: TVar) -> str:
        key = id(tv)
        name = names.get(key)
        if name is None:
            n = len(names)
            name = "'" + letters[n % 26] + ("" if n < 26 else str(n // 26))
            names[key] = name
        return name

    def go(t: Type, prec: int) -> str:
        t = prune(t)
        if isinstance(t, TVar):
            return name_of(t)
        if isinstance(t, TCon):
            return t.name
        if isinstance(t, TFun):
            s = f"{go(t.arg, 1)} -> {go(t.ret, 0)}"
            return f"({s})" if prec > 0 else s
        if isinstance(t, TTuple):
            return "(" + ", ".join(go(e, 0) for e in t.elements) + ")"
        if isinstance(t, TList):
            return "[" + go(t.elem, 0) + "]"
        if isinstance(t, TData):
            if not t.args:
                return t.name
            parts = []
            for a in t.args:
                pa = prune(a)
                s = go(a, 0)
                if isinstance(pa, TFun) or (isinstance(pa, TData) and pa.args):
                    s = f"({s})"
                parts.append(s)
            return t.name + " " + " ".join(parts)
        return "?"

    return go(t, 0)


def unify(a: Type, b: Type) -> None:
    a, b = prune(a), prune(b)
    if a is b:
        return
    if isinstance(a, TVar):
        if occurs(a, b):
            raise TypeInferenceError(
                f"infinite type: {format_type(a)} occurs in {format_type(b)}"
            )
        a.instance = b
        return
    if isinstance(b, TVar):
        if occurs(b, a):
            raise TypeInferenceError(
                f"infinite type: {format_type(b)} occurs in {format_type(a)}"
            )
        b.instance = a
        return
    if isinstance(a, TCon) and isinstance(b, TCon):
        if a.name == b.name:
            return
        raise TypeInferenceError(f"cannot unify {a.name} with {b.name}")
    if isinstance(a, TFun) and isinstance(b, TFun):
        unify(a.arg, b.arg)
        unify(a.ret, b.ret)
        return
    if isinstance(a, TTuple) and isinstance(b, TTuple):
        if len(a.elements) != len(b.elements):
            raise TypeInferenceError(
                f"tuple arity mismatch: {format_type(a)} vs {format_type(b)}"
            )
        for x, y in zip(a.elements, b.elements):
            unify(x, y)
        return
    if isinstance(a, TList) and isinstance(b, TList):
        unify(a.elem, b.elem)
        return
    if isinstance(a, TData) and isinstance(b, TData):
        if a.name != b.name or len(a.args) != len(b.args):
            raise TypeInferenceError(
                f"cannot unify {format_type(a)} with {format_type(b)}"
            )
        for x, y in zip(a.args, b.args):
            unify(x, y)
        return
    raise TypeInferenceError(
        f"cannot unify {format_type(a)} with {format_type(b)}"
    )


def free_tvars(t: Type, out: Optional[set] = None) -> set:
    if out is None:
        out = set()
    t = prune(t)
    if isinstance(t, TVar):
        out.add(t)
    elif isinstance(t, TFun):
        free_tvars(t.arg, out)
        free_tvars(t.ret, out)
    elif isinstance(t, TTuple):
        for e in t.elements:
            free_tvars(e, out)
    elif isinstance(t, TList):
        free_tvars(t.elem, out)
    elif isinstance(t, TData):
        for a in t.args:
            free_tvars(a, out)
    return out


class Scheme:
    __slots__ = ("vars", "type")

    def __init__(self, vars_: set | frozenset, type_: Type):
        self.vars = frozenset(vars_)
        self.type = type_

    def __repr__(self) -> str:
        return f"Scheme({len(self.vars)}, {format_type(self.type)})"


def mono(t: Type) -> Scheme:
    return Scheme(frozenset(), t)


def generalize(env: dict[str, Scheme], t: Type) -> Scheme:
    env_free: set = set()
    for sch in env.values():
        env_free |= free_tvars(sch.type) - sch.vars
    return Scheme(free_tvars(t) - env_free, t)


def instantiate(sch: Scheme) -> Type:
    if not sch.vars:
        return sch.type
    mapping = {tv: fresh_var() for tv in sch.vars}
    return _subst(sch.type, mapping)


def _subst(t: Type, mapping: dict[TVar, Type]) -> Type:
    t = prune(t)
    if isinstance(t, TVar):
        return mapping.get(t, t)
    if isinstance(t, TFun):
        return TFun(_subst(t.arg, mapping), _subst(t.ret, mapping))
    if isinstance(t, TTuple):
        return TTuple(tuple(_subst(e, mapping) for e in t.elements))
    if isinstance(t, TList):
        return TList(_subst(t.elem, mapping))
    if isinstance(t, TData):
        return TData(t.name, tuple(_subst(a, mapping) for a in t.args))
    return t


def resolve_type_expr(ty: TyExpr, params: dict[str, TVar], arities: dict[str, int]) -> Type:
    if ty.name == "__fun":
        if len(ty.args) != 2:
            raise TypeInferenceError("'->' expects two type arguments", ty.pos)
        return TFun(
            resolve_type_expr(ty.args[0], params, arities),
            resolve_type_expr(ty.args[1], params, arities),
        )
    if ty.name == "__tuple":
        return TTuple(tuple(resolve_type_expr(a, params, arities) for a in ty.args))
    if ty.name == "__list":
        if len(ty.args) != 1:
            raise TypeInferenceError("'[]' expects one type argument", ty.pos)
        return TList(resolve_type_expr(ty.args[0], params, arities))
    if ty.name in params:
        if ty.args:
            raise TypeInferenceError(
                f"type variable '{ty.name}' cannot take arguments", ty.pos
            )
        return params[ty.name]
    if ty.name == "int":
        if ty.args:
            raise TypeInferenceError("'int' does not take type arguments", ty.pos)
        return INT
    if ty.name == "bool":
        if ty.args:
            raise TypeInferenceError("'bool' does not take type arguments", ty.pos)
        return BOOL
    if ty.name in arities:
        expected = arities[ty.name]
        if len(ty.args) != expected:
            raise TypeInferenceError(
                f"type '{ty.name}' expects {expected} argument(s), got {len(ty.args)}",
                ty.pos,
            )
        return TData(
            ty.name,
            tuple(resolve_type_expr(a, params, arities) for a in ty.args),
        )
    raise TypeInferenceError(f"unknown type '{ty.name}'", ty.pos)


def register_type_decl(decl: TypeDecl, tenv: dict[str, Scheme], arities: dict[str, int]) -> None:
    if decl.name in arities or decl.name in ("int", "bool"):
        raise TypeInferenceError(f"type '{decl.name}' is already defined", decl.pos)
    if len(set(decl.params)) != len(decl.params):
        raise TypeInferenceError("duplicate type parameter", decl.pos)
    arities[decl.name] = len(decl.params)
    try:
        pvars = {p: fresh_var() for p in decl.params}
        result = TData(decl.name, tuple(pvars[p] for p in decl.params))
        new_schemes: dict[str, Scheme] = {}
        for con in decl.constructors:
            if con.name in tenv or con.name in new_schemes:
                raise TypeInferenceError(f"constructor '{con.name}' is already defined", con.pos)
            field_types = [resolve_type_expr(f, pvars, arities) for f in con.fields]
            t = result
            for ft in reversed(field_types):
                t = TFun(ft, t)
            new_schemes[con.name] = Scheme(set(pvars.values()), t)
    except MiniMLError:
        arities.pop(decl.name, None)
        raise
    tenv.update(new_schemes)


def format_type_expr(ty: TyExpr) -> str:
    if ty.name == "__fun":
        return f"{format_type_expr(ty.args[0])} -> {format_type_expr(ty.args[1])}"
    if ty.name == "__tuple":
        return "(" + ", ".join(format_type_expr(a) for a in ty.args) + ")"
    if ty.name == "__list":
        return "[" + format_type_expr(ty.args[0]) + "]"
    if not ty.args:
        return ty.name
    parts = []
    for a in ty.args:
        s = format_type_expr(a)
        if a.name == "__fun" or (a.args and a.name not in ("__tuple", "__list")):
            s = f"({s})"
        parts.append(s)
    return ty.name + " " + " ".join(parts)


def format_type_decl(decl: TypeDecl) -> str:
    parts = []
    for con in decl.constructors:
        if con.fields:
            rendered = []
            for f in con.fields:
                s = format_type_expr(f)
                if f.name == "__fun" or (f.args and f.name not in ("__tuple", "__list")):
                    s = f"({s})"
                rendered.append(s)
            parts.append(con.name + " " + " ".join(rendered))
        else:
            parts.append(con.name)
    head = "type " + decl.name
    if decl.params:
        head += " " + " ".join(decl.params)
    return head + " = " + " | ".join(parts)


class TypeChecker:
    def __init__(self, arities: dict[str, int]):
        self.arities = arities

    def infer(self, expr: Expr, env: dict[str, Scheme]) -> Type:
        try:
            return self._infer(expr, env)
        except TypeInferenceError as exc:
            if exc.pos is None:
                exc.pos = expr.pos
            raise

    def _infer(self, e: Expr, env: dict[str, Scheme]) -> Type:
        if isinstance(e, IntLit):
            return INT
        if isinstance(e, BoolLit):
            return BOOL
        if isinstance(e, Var):
            scheme = env.get(e.name)
            if scheme is None:
                raise TypeInferenceError(f"unbound variable '{e.name}'", e.pos)
            return instantiate(scheme)
        if isinstance(e, BinOp):
            return self._infer_binop(e, env)
        if isinstance(e, If):
            unify(self.infer(e.cond, env), BOOL)
            then_t = self.infer(e.then_, env)
            else_t = self.infer(e.else_, env)
            unify(then_t, else_t)
            return then_t
        if isinstance(e, Fun):
            arg_t = fresh_var()
            body_t = self.infer(e.body, {**env, e.param: mono(arg_t)})
            return TFun(arg_t, body_t)
        if isinstance(e, App):
            fn_t = self.infer(e.fn, env)
            arg_t = self.infer(e.arg, env)
            ret_t = fresh_var()
            unify(fn_t, TFun(arg_t, ret_t))
            return ret_t
        if isinstance(e, Let):
            if e.rec_ and not isinstance(e.value, Fun):
                raise TypeInferenceError("let rec requires a function", e.pos)
            if not e.rec_:
                val_t = self.infer(e.value, env)
                scheme = generalize(env, val_t)
                return self.infer(e.body, {**env, e.name: scheme})
            tv = fresh_var()
            env_rec = {**env, e.name: mono(tv)}
            val_t = self.infer(e.value, env_rec)
            unify(tv, val_t)
            scheme = generalize(env, val_t)
            return self.infer(e.body, {**env, e.name: scheme})
        if isinstance(e, LetPat):
            val_t = self.infer(e.value, env)
            bindings: dict[str, Scheme] = {}
            self.infer_pattern(e.pat, val_t, env, bindings)
            return self.infer(e.body, {**env, **bindings})
        if isinstance(e, TupleLit):
            return TTuple(tuple(self.infer(x, env) for x in e.elements))
        if isinstance(e, ListLit):
            elem_t = fresh_var()
            for x in e.elements:
                unify(self.infer(x, env), elem_t)
            return TList(elem_t)
        if isinstance(e, Match):
            return self._infer_match(e, env)
        raise TypeInferenceError("internal: unknown expression", getattr(e, "pos", None))

    def _infer_binop(self, e: BinOp, env: dict[str, Scheme]) -> Type:
        left_t = self.infer(e.left, env)
        right_t = self.infer(e.right, env)
        if e.op in ("+", "-", "*", "/"):
            unify(left_t, INT)
            unify(right_t, INT)
            return INT
        if e.op in ("==", "!=", "<", ">", "<=", ">="):
            unify(left_t, INT)
            unify(right_t, INT)
            return BOOL
        if e.op in ("&&", "||"):
            unify(left_t, BOOL)
            unify(right_t, BOOL)
            return BOOL
        raise TypeInferenceError(f"unknown operator '{e.op}'", e.pos)

    def _infer_match(self, e: Match, env: dict[str, Scheme]) -> Type:
        scrut_t = self.infer(e.scrutinee, env)
        result_t = fresh_var()
        for br in e.branches:
            bindings: dict[str, Scheme] = {}
            self.infer_pattern(br.pat, scrut_t, env, bindings)
            env_b = {**env, **bindings}
            if br.guard is not None:
                unify(self.infer(br.guard, env_b), BOOL)
            body_t = self.infer(br.body, env_b)
            unify(result_t, body_t)
        return result_t

    def infer_pattern(self, pat: Pattern, expected: Type, env: dict[str, Scheme],
                      bindings: dict[str, Scheme]) -> None:
        try:
            self._infer_pattern(pat, expected, env, bindings)
        except TypeInferenceError as exc:
            if exc.pos is None:
                exc.pos = pat.pos
            raise

    def _infer_pattern(self, pat: Pattern, expected: Type, env: dict[str, Scheme],
                       bindings: dict[str, Scheme]) -> None:
        if isinstance(pat, PatWild):
            return
        if isinstance(pat, PatVar):
            if pat.name in bindings:
                raise TypeInferenceError(
                    f"variable '{pat.name}' is bound more than once in this pattern",
                    pat.pos,
                )
            bindings[pat.name] = mono(expected)
            return
        if isinstance(pat, PatInt):
            unify(expected, INT)
            return
        if isinstance(pat, PatBool):
            unify(expected, BOOL)
            return
        if isinstance(pat, PatTuple):
            ts = [fresh_var() for _ in pat.elements]
            unify(expected, TTuple(tuple(ts)))
            for sub, t in zip(pat.elements, ts):
                self.infer_pattern(sub, t, env, bindings)
            return
        if isinstance(pat, PatNil):
            unify(expected, TList(fresh_var()))
            return
        if isinstance(pat, PatCons):
            elem = fresh_var()
            unify(expected, TList(elem))
            self.infer_pattern(pat.head, elem, env, bindings)
            self.infer_pattern(pat.tail, expected, env, bindings)
            return
        if isinstance(pat, PatCon):
            scheme = env.get(pat.name)
            if scheme is None:
                raise TypeInferenceError(f"unknown constructor '{pat.name}'", pat.pos)
            ct = instantiate(scheme)
            arg_types: list[Type] = []
            cur = prune(ct)
            while isinstance(cur, TFun):
                arg_types.append(cur.arg)
                cur = prune(cur.ret)
            if len(pat.args) != len(arg_types):
                raise TypeInferenceError(
                    f"constructor '{pat.name}' expects {len(arg_types)} argument(s), "
                    f"got {len(pat.args)}",
                    pat.pos,
                )
            unify(cur, expected)
            for sub, at in zip(pat.args, arg_types):
                self.infer_pattern(sub, at, env, bindings)
            return
        raise TypeInferenceError("internal: unknown pattern", getattr(pat, "pos", None))


OP_CONST, OP_LOAD_LOCAL, OP_LOAD_UPVAL, OP_LOAD_GLOBAL, OP_STORE_LOCAL, OP_POP, \
    OP_DUP, OP_JUMP, OP_JUMP_IF_FALSE, OP_JUMP_IF_TRUE, OP_MAKE_CLOSURE, \
    OP_CALL, OP_TAILCALL, OP_RETURN, OP_MAKE_TUPLE, OP_MAKE_LIST, OP_GET_FIELD, \
    OP_LIST_EMPTY, OP_LIST_HEAD, OP_LIST_TAIL, OP_MAKE_CON, OP_IS_CON, \
    OP_BINOP, OP_FAIL = range(24)

OP_NAMES = (
    "CONST", "LOAD_LOCAL", "LOAD_UPVAL", "LOAD_GLOBAL", "STORE_LOCAL", "POP",
    "DUP", "JUMP", "JUMP_IF_FALSE", "JUMP_IF_TRUE", "MAKE_CLOSURE", "CALL",
    "TAILCALL", "RETURN", "MAKE_TUPLE", "MAKE_LIST", "GET_FIELD", "LIST_EMPTY",
    "LIST_HEAD", "LIST_TAIL", "MAKE_CON", "IS_CON", "BINOP", "FAIL",
)


class Code:
    __slots__ = (
        "name", "arity", "instrs", "consts", "positions", "local_count",
        "upvalue_names",
    )

    def __init__(self, name: str, arity: int, instrs: list, consts: list,
                 positions: list, local_count: int, upvalue_names: tuple):
        self.name = name
        self.arity = arity
        self.instrs = instrs
        self.consts = consts
        self.positions = positions
        self.local_count = local_count
        self.upvalue_names = upvalue_names


class Closure:
    __slots__ = ("code", "upvalues")

    def __init__(self, code: Code, upvalues: list):
        self.code = code
        self.upvalues = upvalues


class VCon:
    __slots__ = ("name", "fields")

    def __init__(self, name: str, fields: tuple):
        self.name = name
        self.fields = fields


class VBuiltin:
    __slots__ = ("name", "fn")

    def __init__(self, name: str, fn: Callable[[Any], Any]):
        self.name = name
        self.fn = fn


class Frame:
    __slots__ = ("code", "ip", "locals", "upvalues")

    def __init__(self, code: Code, ip: int, locals_: list, upvalues: tuple):
        self.code = code
        self.ip = ip
        self.locals = locals_
        self.upvalues = upvalues


class FnCompiler:
    def __init__(self, parent: Optional[FnCompiler], name: str, arity: int):
        self.parent = parent
        self.name = name
        self.arity = arity
        self.instrs: list = []
        self.positions: list = []
        self.consts: list = []
        self.scopes: list[dict[str, int]] = [{}]
        self.slot_count = arity
        self.upvalues: list[str] = []
        self.upvalue_sources: list[tuple[int, int]] = []
        self.upvalue_index: dict[str, int] = {}
        self.self_name: Optional[str] = None
        self.cur_pos: Pos = (1, 1)

    def emit(self, op: int, *args: Any) -> int:
        self.instrs.append((op,) + args)
        self.positions.append(self.cur_pos)
        return len(self.instrs) - 1

    def emit_placeholder(self, op: int) -> int:
        self.instrs.append((op, -1))
        self.positions.append(self.cur_pos)
        return len(self.instrs) - 1

    def patch(self, idx: int, target: int) -> None:
        ins = self.instrs[idx]
        self.instrs[idx] = (ins[0], target)

    def const(self, value: Any) -> int:
        self.consts.append(value)
        return len(self.consts) - 1

    def alloc_local(self) -> int:
        slot = self.slot_count
        self.slot_count += 1
        return slot

    def push_scope(self) -> None:
        self.scopes.append({})

    def pop_scope(self) -> None:
        self.scopes.pop()

    def bind_existing(self, name: str, slot: int) -> None:
        self.scopes[-1][name] = slot

    def resolve_local(self, name: str) -> Optional[int]:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def resolve_upvalue(self, name: str) -> Optional[int]:
        idx = self.upvalue_index.get(name)
        if idx is not None:
            return idx
        if self.self_name == name:
            idx = len(self.upvalues)
            self.upvalues.append(name)
            self.upvalue_sources.append((2, 0))
            self.upvalue_index[name] = idx
            return idx
        if self.parent is None:
            return None
        src = self.parent.provide_upvalue_source(name)
        if src is None:
            return None
        idx = len(self.upvalues)
        self.upvalues.append(name)
        self.upvalue_sources.append(src)
        self.upvalue_index[name] = idx
        return idx

    def provide_upvalue_source(self, name: str) -> Optional[tuple[int, int]]:
        slot = self.resolve_local(name)
        if slot is not None:
            return (0, slot)
        up = self.resolve_upvalue(name)
        if up is not None:
            return (1, up)
        return None

    def finish(self) -> Code:
        return Code(
            self.name, self.arity, self.instrs, self.consts, self.positions,
            self.slot_count, tuple(self.upvalues),
        )

    def compile(self, expr: Expr, tail: bool) -> None:
        prev = self.cur_pos
        self.cur_pos = expr.pos
        self._compile(expr, tail)
        self.cur_pos = prev

    def _compile_fun(self, fun: Fun, self_name: Optional[str] = None) -> None:
        child = FnCompiler(self, "<fn>", 1)
        child.self_name = self_name
        child.bind_existing(fun.param, 0)
        child.compile(fun.body, True)
        code = child.finish()
        idx = self.const(code)
        self.emit(OP_MAKE_CLOSURE, idx, tuple(child.upvalue_sources))

    def _compile(self, expr: Expr, tail: bool) -> None:
        if isinstance(expr, IntLit):
            self.emit(OP_CONST, self.const(expr.value))
            if tail:
                self.emit(OP_RETURN)
            return
        if isinstance(expr, BoolLit):
            self.emit(OP_CONST, self.const(expr.value))
            if tail:
                self.emit(OP_RETURN)
            return
        if isinstance(expr, Var):
            slot = self.resolve_local(expr.name)
            if slot is not None:
                self.emit(OP_LOAD_LOCAL, slot)
            else:
                up = self.resolve_upvalue(expr.name)
                if up is not None:
                    self.emit(OP_LOAD_UPVAL, up)
                else:
                    self.emit(OP_LOAD_GLOBAL, expr.name)
            if tail:
                self.emit(OP_RETURN)
            return
        if isinstance(expr, Fun):
            self._compile_fun(expr)
            if tail:
                self.emit(OP_RETURN)
            return
        if isinstance(expr, App):
            self.compile(expr.fn, False)
            self.compile(expr.arg, False)
            self.emit(OP_TAILCALL if tail else OP_CALL)
            return
        if isinstance(expr, If):
            self.compile(expr.cond, False)
            jf = self.emit_placeholder(OP_JUMP_IF_FALSE)
            self.compile(expr.then_, tail)
            if tail:
                self.patch(jf, len(self.instrs))
                self.compile(expr.else_, True)
            else:
                je = self.emit_placeholder(OP_JUMP)
                self.patch(jf, len(self.instrs))
                self.compile(expr.else_, False)
                self.patch(je, len(self.instrs))
            return
        if isinstance(expr, BinOp):
            if expr.op in ("&&", "||"):
                self.compile(expr.left, False)
                self.emit(OP_DUP)
                j = self.emit_placeholder(
                    OP_JUMP_IF_FALSE if expr.op == "&&" else OP_JUMP_IF_TRUE
                )
                self.emit(OP_POP)
                self.compile(expr.right, False)
                self.patch(j, len(self.instrs))
            else:
                self.compile(expr.left, False)
                self.compile(expr.right, False)
                self.emit(OP_BINOP, expr.op)
            if tail:
                self.emit(OP_RETURN)
            return
        if isinstance(expr, Let):
            if not expr.rec_:
                self.compile(expr.value, False)
                slot = self.alloc_local()
                self.emit(OP_STORE_LOCAL, slot)
                self.push_scope()
                self.bind_existing(expr.name, slot)
                self.compile(expr.body, tail)
                self.pop_scope()
            else:
                if not isinstance(expr.value, Fun):
                    raise TypeInferenceError("let rec requires a function", expr.pos)
                slot = self.alloc_local()
                self.push_scope()
                self.bind_existing(expr.name, slot)
                self._compile_fun(expr.value, self_name=expr.name)
                self.emit(OP_STORE_LOCAL, slot)
                self.compile(expr.body, tail)
                self.pop_scope()
            return
        if isinstance(expr, LetPat):
            slot = self.alloc_local()
            self.compile(expr.value, False)
            self.emit(OP_STORE_LOCAL, slot)
            self.push_scope()
            fails: list[int] = []
            self.compile_pattern(expr.pat, slot, fails)
            self.compile(expr.body, tail)
            if tail:
                here = len(self.instrs)
                for j in fails:
                    self.patch(j, here)
                self.emit(OP_FAIL, "let pattern match failed")
            else:
                je = self.emit_placeholder(OP_JUMP)
                here = len(self.instrs)
                for j in fails:
                    self.patch(j, here)
                self.emit(OP_FAIL, "let pattern match failed")
                self.patch(je, len(self.instrs))
            self.pop_scope()
            return
        if isinstance(expr, TupleLit):
            for x in expr.elements:
                self.compile(x, False)
            self.emit(OP_MAKE_TUPLE, len(expr.elements))
            if tail:
                self.emit(OP_RETURN)
            return
        if isinstance(expr, ListLit):
            for x in expr.elements:
                self.compile(x, False)
            self.emit(OP_MAKE_LIST, len(expr.elements))
            if tail:
                self.emit(OP_RETURN)
            return
        if isinstance(expr, Match):
            self._compile_match(expr, tail)
            return
        raise EvalError("internal: unknown expression", getattr(expr, "pos", None))

    def _compile_match(self, expr: Match, tail: bool) -> None:
        scrut_slot = self.alloc_local()
        self.compile(expr.scrutinee, False)
        self.emit(OP_STORE_LOCAL, scrut_slot)
        end_jumps: list[int] = []
        for br in expr.branches:
            self.push_scope()
            fails: list[int] = []
            self.compile_pattern(br.pat, scrut_slot, fails)
            if br.guard is not None:
                self.compile(br.guard, False)
                fails.append(self.emit_placeholder(OP_JUMP_IF_FALSE))
            self.compile(br.body, tail)
            if not tail:
                end_jumps.append(self.emit_placeholder(OP_JUMP))
            here = len(self.instrs)
            for j in fails:
                self.patch(j, here)
            self.pop_scope()
        self.emit(OP_FAIL, "non-exhaustive match")
        end = len(self.instrs)
        for j in end_jumps:
            self.patch(j, end)

    def compile_pattern(self, pat: Pattern, slot: int, fails: list[int]) -> None:
        if isinstance(pat, PatWild):
            return
        if isinstance(pat, PatVar):
            self.emit(OP_LOAD_LOCAL, slot)
            bslot = self.alloc_local()
            self.bind_existing(pat.name, bslot)
            self.emit(OP_STORE_LOCAL, bslot)
            return
        if isinstance(pat, PatInt):
            self.emit(OP_LOAD_LOCAL, slot)
            self.emit(OP_CONST, self.const(pat.value))
            self.emit(OP_BINOP, "==")
            fails.append(self.emit_placeholder(OP_JUMP_IF_FALSE))
            return
        if isinstance(pat, PatBool):
            self.emit(OP_LOAD_LOCAL, slot)
            self.emit(OP_CONST, self.const(pat.value))
            self.emit(OP_BINOP, "==")
            fails.append(self.emit_placeholder(OP_JUMP_IF_FALSE))
            return
        if isinstance(pat, PatTuple):
            for i, sub in enumerate(pat.elements):
                tmp = self.alloc_local()
                self.emit(OP_LOAD_LOCAL, slot)
                self.emit(OP_GET_FIELD, i)
                self.emit(OP_STORE_LOCAL, tmp)
                self.compile_pattern(sub, tmp, fails)
            return
        if isinstance(pat, PatNil):
            self.emit(OP_LOAD_LOCAL, slot)
            self.emit(OP_LIST_EMPTY)
            fails.append(self.emit_placeholder(OP_JUMP_IF_FALSE))
            return
        if isinstance(pat, PatCons):
            self.emit(OP_LOAD_LOCAL, slot)
            self.emit(OP_LIST_EMPTY)
            fails.append(self.emit_placeholder(OP_JUMP_IF_TRUE))
            th = self.alloc_local()
            self.emit(OP_LOAD_LOCAL, slot)
            self.emit(OP_LIST_HEAD)
            self.emit(OP_STORE_LOCAL, th)
            tt = self.alloc_local()
            self.emit(OP_LOAD_LOCAL, slot)
            self.emit(OP_LIST_TAIL)
            self.emit(OP_STORE_LOCAL, tt)
            self.compile_pattern(pat.head, th, fails)
            self.compile_pattern(pat.tail, tt, fails)
            return
        if isinstance(pat, PatCon):
            self.emit(OP_LOAD_LOCAL, slot)
            self.emit(OP_IS_CON, pat.name)
            fails.append(self.emit_placeholder(OP_JUMP_IF_FALSE))
            for i, sub in enumerate(pat.args):
                tmp = self.alloc_local()
                self.emit(OP_LOAD_LOCAL, slot)
                self.emit(OP_GET_FIELD, i)
                self.emit(OP_STORE_LOCAL, tmp)
                self.compile_pattern(sub, tmp, fails)
            return
        raise EvalError("internal: unknown pattern", getattr(pat, "pos", None))


def compile_toplevel(expr: Expr) -> Code:
    c = FnCompiler(None, "<module>", 0)
    c.compile(expr, True)
    return c.finish()


def disassemble_code(code: Code, indent: int = 0) -> str:
    pad = "  " * indent
    lines = [
        f"{pad}code {code.name} (arity={code.arity}, locals={code.local_count}, "
        f"upvalues={len(code.upvalue_names)})"
    ]
    for i, ins in enumerate(code.instrs):
        op = ins[0]
        name = OP_NAMES[op]
        rest: list[str] = []
        if op == OP_CONST:
            val = code.consts[ins[1]]
            rest.append(f"<code {val.name}>" if isinstance(val, Code) else repr(val))
        else:
            for a in ins[1:]:
                if isinstance(a, Code):
                    rest.append(f"<code {a.name}>")
                elif isinstance(a, str):
                    rest.append(a)
                else:
                    rest.append(str(a))
        lines.append(f"{pad}{i:4d}  {name:<13} " + " ".join(rest))
    for c in code.consts:
        if isinstance(c, Code):
            lines.append(disassemble_code(c, indent + 1))
    return "\n".join(lines)


def _trunc_div(a: int, b: int) -> int:
    if b == 0:
        raise EvalError("division by zero")
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _mod(a: int, b: int) -> int:
    return a - _trunc_div(a, b) * b


def _head(xs: list) -> Any:
    if not xs:
        raise EvalError("head of empty list")
    return xs[0]


def _tail(xs: list) -> list:
    if not xs:
        raise EvalError("tail of empty list")
    return list(xs[1:])


def _nth(xs: list, i: int) -> Any:
    if i < 0 or i >= len(xs):
        raise EvalError("index out of range")
    return xs[i]


def _apply_binop(op: str, l: Any, r: Any, pos: Pos) -> Any:
    if op == "+":
        return l + r
    if op == "-":
        return l - r
    if op == "*":
        return l * r
    if op == "/":
        if r == 0:
            raise EvalError("division by zero", pos)
        return _trunc_div(l, r)
    if op == "==":
        return l == r
    if op == "!=":
        return l != r
    if op == "<":
        return l < r
    if op == ">":
        return l > r
    if op == "<=":
        return l <= r
    if op == ">=":
        return l >= r
    if op == "&&":
        return bool(l and r)
    if op == "||":
        return bool(l or r)
    raise EvalError(f"unknown operator '{op}'", pos)


def run_code(code: Code, globals_: dict[str, Any]) -> Any:
    frames = [Frame(code, 0, [None] * code.local_count, ())]
    stack: list[Any] = []
    while True:
        frame = frames[-1]
        instr = frame.code.instrs[frame.ip]
        frame.ip += 1
        op = instr[0]
        if op == OP_CONST:
            stack.append(frame.code.consts[instr[1]])
        elif op == OP_LOAD_LOCAL:
            stack.append(frame.locals[instr[1]])
        elif op == OP_LOAD_UPVAL:
            stack.append(frame.upvalues[instr[1]])
        elif op == OP_LOAD_GLOBAL:
            name = instr[1]
            if name not in globals_:
                raise EvalError(
                    f"unbound variable '{name}'", frame.code.positions[frame.ip - 1]
                )
            stack.append(globals_[name])
        elif op == OP_STORE_LOCAL:
            frame.locals[instr[1]] = stack.pop()
        elif op == OP_POP:
            stack.pop()
        elif op == OP_DUP:
            stack.append(stack[-1])
        elif op == OP_JUMP:
            frame.ip = instr[1]
        elif op == OP_JUMP_IF_FALSE:
            if not stack.pop():
                frame.ip = instr[1]
        elif op == OP_JUMP_IF_TRUE:
            if stack.pop():
                frame.ip = instr[1]
        elif op == OP_MAKE_CLOSURE:
            code_obj = frame.code.consts[instr[1]]
            sources = instr[2]
            ups: list[Any] = [None] * len(sources)
            self_slot = -1
            for j, (kind, idx) in enumerate(sources):
                if kind == 0:
                    ups[j] = frame.locals[idx]
                elif kind == 1:
                    ups[j] = frame.upvalues[idx]
                else:
                    self_slot = j
            closure = Closure(code_obj, ups)
            if self_slot >= 0:
                ups[self_slot] = closure
            stack.append(closure)
        elif op == OP_CALL:
            arg = stack.pop()
            callee = stack.pop()
            if isinstance(callee, Closure):
                c = callee.code
                frames.append(Frame(c, 0, [arg] + [None] * (c.local_count - 1), callee.upvalues))
            elif isinstance(callee, VBuiltin):
                try:
                    stack.append(callee.fn(arg))
                except EvalError as exc:
                    if exc.pos is None:
                        exc.pos = frame.code.positions[frame.ip - 1]
                    raise
            else:
                raise EvalError(
                    "attempt to apply a non-function", frame.code.positions[frame.ip - 1]
                )
        elif op == OP_TAILCALL:
            arg = stack.pop()
            callee = stack.pop()
            if isinstance(callee, Closure):
                c = callee.code
                frame.code = c
                frame.ip = 0
                frame.locals = [arg] + [None] * (c.local_count - 1)
                frame.upvalues = callee.upvalues
            elif isinstance(callee, VBuiltin):
                try:
                    value = callee.fn(arg)
                except EvalError as exc:
                    if exc.pos is None:
                        exc.pos = frame.code.positions[frame.ip - 1]
                    raise
                frames.pop()
                if not frames:
                    return value
                stack.append(value)
            else:
                raise EvalError(
                    "attempt to apply a non-function", frame.code.positions[frame.ip - 1]
                )
        elif op == OP_RETURN:
            value = stack.pop()
            frames.pop()
            if not frames:
                return value
            stack.append(value)
        elif op == OP_MAKE_TUPLE:
            n = instr[1]
            if n:
                elems = tuple(stack[-n:])
                del stack[-n:]
            else:
                elems = ()
            stack.append(elems)
        elif op == OP_MAKE_LIST:
            n = instr[1]
            if n:
                elems = list(stack[-n:])
                del stack[-n:]
            else:
                elems = []
            stack.append(elems)
        elif op == OP_GET_FIELD:
            v = stack.pop()
            i = instr[1]
            if isinstance(v, VCon):
                stack.append(v.fields[i])
            else:
                stack.append(v[i])
        elif op == OP_LIST_EMPTY:
            v = stack.pop()
            stack.append(len(v) == 0)
        elif op == OP_LIST_HEAD:
            v = stack.pop()
            if not v:
                raise EvalError("head of empty list", frame.code.positions[frame.ip - 1])
            stack.append(v[0])
        elif op == OP_LIST_TAIL:
            v = stack.pop()
            if not v:
                raise EvalError("tail of empty list", frame.code.positions[frame.ip - 1])
            stack.append(list(v[1:]))
        elif op == OP_MAKE_CON:
            n = instr[2]
            if n:
                fields = tuple(stack[-n:])
                del stack[-n:]
            else:
                fields = ()
            stack.append(VCon(instr[1], fields))
        elif op == OP_IS_CON:
            v = stack.pop()
            stack.append(isinstance(v, VCon) and v.name == instr[1])
        elif op == OP_BINOP:
            b = stack.pop()
            a = stack.pop()
            stack.append(_apply_binop(instr[1], a, b, frame.code.positions[frame.ip - 1]))
        elif op == OP_FAIL:
            raise EvalError(instr[1], frame.code.positions[frame.ip - 1])
        else:
            raise EvalError("internal: bad opcode", frame.code.positions[frame.ip - 1])


def format_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, tuple):
        return "(" + ", ".join(format_value(x) for x in v) + ")"
    if isinstance(v, list):
        return "[" + ", ".join(format_value(x) for x in v) + "]"
    if isinstance(v, VCon):
        if not v.fields:
            return v.name
        parts = []
        for f in v.fields:
            s = format_value(f)
            if isinstance(f, VCon) and f.fields:
                s = f"({s})"
            parts.append(s)
        return v.name + " " + " ".join(parts)
    if isinstance(v, (Closure, VBuiltin)):
        return "<fun>"
    return str(v)


def make_constructor_value(name: str, arity: int) -> Any:
    if arity == 0:
        return VCon(name, ())

    def build(args: tuple) -> Any:
        if len(args) == arity:
            return VCon(name, tuple(args))
        return VBuiltin(name, lambda x: build(args + (x,)))

    return build(())


def install_constructors(decl: TypeDecl, venv: dict[str, Any]) -> None:
    for con in decl.constructors:
        venv[con.name] = make_constructor_value(con.name, len(con.fields))


def build_global_env() -> tuple[dict[str, Scheme], dict[str, Any]]:
    tenv: dict[str, Scheme] = {}
    venv: dict[str, Any] = {}

    def unary(name: str, t: Type, fn: Callable[[Any], Any]) -> None:
        tenv[name] = mono(t)
        venv[name] = VBuiltin(name, fn)

    def binary(name: str, a: Type, b: Type, r: Type,
               f: Callable[[Any, Any], Any]) -> None:
        tenv[name] = mono(TFun(a, TFun(b, r)))
        venv[name] = VBuiltin(name, lambda x: VBuiltin(name, lambda y: f(x, y)))

    binary("+", INT, INT, INT, operator.add)
    binary("-", INT, INT, INT, operator.sub)
    binary("*", INT, INT, INT, operator.mul)
    binary("/", INT, INT, INT, _trunc_div)
    binary("==", INT, INT, BOOL, operator.eq)
    binary("!=", INT, INT, BOOL, operator.ne)
    binary("<", INT, INT, BOOL, operator.lt)
    binary(">", INT, INT, BOOL, operator.gt)
    binary("<=", INT, INT, BOOL, operator.le)
    binary(">=", INT, INT, BOOL, operator.ge)
    binary("mod", INT, INT, INT, _mod)
    binary("min", INT, INT, INT, min)
    binary("max", INT, INT, INT, max)
    binary("range", INT, INT, TList(INT), lambda a, b: list(range(a, b)))

    unary("not", TFun(BOOL, BOOL), lambda x: not x)
    unary("neg", TFun(INT, INT), lambda x: -x)
    unary("abs", TFun(INT, INT), abs)

    a, b = fresh_var(), fresh_var()
    tenv["pair"] = Scheme({a, b}, TFun(a, TFun(b, TTuple((a, b)))))
    venv["pair"] = VBuiltin("pair", lambda x: VBuiltin("pair", lambda y: (x, y)))

    a, b = fresh_var(), fresh_var()
    tenv["fst"] = Scheme({a, b}, TFun(TTuple((a, b)), a))
    venv["fst"] = VBuiltin("fst", lambda p: p[0])

    a, b = fresh_var(), fresh_var()
    tenv["snd"] = Scheme({a, b}, TFun(TTuple((a, b)), b))
    venv["snd"] = VBuiltin("snd", lambda p: p[1])

    a = fresh_var()
    tenv["cons"] = Scheme({a}, TFun(a, TFun(TList(a), TList(a))))
    venv["cons"] = VBuiltin("cons", lambda x: VBuiltin("cons", lambda xs: [x] + list(xs)))

    a = fresh_var()
    tenv["head"] = Scheme({a}, TFun(TList(a), a))
    venv["head"] = VBuiltin("head", _head)

    a = fresh_var()
    tenv["tail"] = Scheme({a}, TFun(TList(a), TList(a)))
    venv["tail"] = VBuiltin("tail", _tail)

    a = fresh_var()
    tenv["isnil"] = Scheme({a}, TFun(TList(a), BOOL))
    venv["isnil"] = VBuiltin("isnil", lambda xs: len(xs) == 0)

    a = fresh_var()
    tenv["length"] = Scheme({a}, TFun(TList(a), INT))
    venv["length"] = VBuiltin("length", lambda xs: len(xs))

    a = fresh_var()
    tenv["nth"] = Scheme({a}, TFun(TList(a), TFun(INT, a)))
    venv["nth"] = VBuiltin("nth", lambda xs: VBuiltin("nth", lambda i: _nth(xs, i)))

    a = fresh_var()
    tenv["append"] = Scheme({a}, TFun(TList(a), TFun(TList(a), TList(a))))
    venv["append"] = VBuiltin(
        "append", lambda xs: VBuiltin("append", lambda ys: list(xs) + list(ys))
    )

    a = fresh_var()
    tenv["nil"] = Scheme({a}, TList(a))
    venv["nil"] = []

    return tenv, venv


@dataclass(slots=True)
class Result:
    ok: bool
    kind: str = "expr"
    name: str = ""
    type_str: str = ""
    value_str: str = ""
    decl_str: str = ""
    error: Optional[MiniMLError] = None


class Session:
    def __init__(self, show_disasm: bool = False):
        self.tenv, self.venv = build_global_env()
        self.type_arities: dict[str, int] = {}
        self.show_disasm = show_disasm

    def run_statement(self, tokens: list[Token]) -> Result:
        try:
            stmt = Parser(tokens).parse_toplevel()
            if isinstance(stmt, TypeDecl):
                register_type_decl(stmt, self.tenv, self.type_arities)
                install_constructors(stmt, self.venv)
                return Result(ok=True, kind="type", decl_str=format_type_decl(stmt))
            checker = TypeChecker(self.type_arities)
            if isinstance(stmt, TopLet):
                if stmt.rec_ and not isinstance(stmt.value, Fun):
                    raise TypeInferenceError("let rec requires a function", stmt.pos)
                if stmt.rec_:
                    tv = fresh_var()
                    env_rec = {**self.tenv, stmt.name: mono(tv)}
                    val_t = checker.infer(stmt.value, env_rec)
                    unify(tv, val_t)
                    scheme = generalize(self.tenv, val_t)
                else:
                    val_t = checker.infer(stmt.value, self.tenv)
                    scheme = generalize(self.tenv, val_t)
                code = compile_toplevel(stmt.value)
                if self.show_disasm:
                    print(disassemble_code(code))
                value = run_code(code, self.venv)
                self.tenv[stmt.name] = scheme
                self.venv[stmt.name] = value
                return Result(
                    ok=True, kind="bind", name=stmt.name,
                    type_str=format_type(scheme.type), value_str=format_value(value),
                )
            t = checker.infer(stmt, self.tenv)
            code = compile_toplevel(stmt)
            if self.show_disasm:
                print(disassemble_code(code))
            value = run_code(code, self.venv)
            return Result(
                ok=True, kind="expr", type_str=format_type(t), value_str=format_value(value)
            )
        except MiniMLError as exc:
            return Result(ok=False, error=exc)


def split_statements(tokens: list[Token]) -> list[list[Token]]:
    groups: list[list[Token]] = []
    cur: list[Token] = []
    for tok in tokens:
        if tok.kind == "EOF":
            break
        if tok.kind == "OP" and tok.value == ";":
            if cur:
                groups.append(cur + [Token("EOF", None, tok.pos)])
                cur = []
        else:
            cur.append(tok)
    if cur:
        groups.append(cur + [Token("EOF", None, cur[-1].pos)])
    return groups


def evaluate_source(source: str, session: Optional[Session] = None) -> list[Result]:
    if session is None:
        session = Session()
    results: list[Result] = []
    try:
        tokens = tokenize(source)
    except LexError as exc:
        return [Result(ok=False, error=exc)]
    for stmt in split_statements(tokens):
        results.append(session.run_statement(stmt))
    return results


def print_result(res: Result) -> None:
    if res.ok:
        if res.kind == "expr":
            print(
                f"{Style.bold('val it')} : {Style.cyan(res.type_str)}"
                f" = {Style.green(res.value_str)}"
            )
        elif res.kind == "bind":
            print(
                f"{Style.bold('val ' + res.name)} : {Style.cyan(res.type_str)}"
                f" = {Style.green(res.value_str)}"
            )
        else:
            print(Style.cyan(res.decl_str))
    elif res.error is not None:
        e = res.error
        where = f" at {e.pos[0]}:{e.pos[1]}" if e.pos else ""
        print(Style.red(f"!! {e.kind}{where}: {e.msg}"))


DEMO: list[tuple[str, list[str]]] = [
    (
        "1 · 基本表达式",
        [
            "1 + 2 * 3",
            "let x = 10 in x * x",
            "if 1 < 2 then 100 else 0",
            "(1 + 2, 3 * 4)",
            "neg 5",
            "mod 7 3",
            "range 1 5",
        ],
    ),
    (
        "2 · 一等函数与 let-多态",
        [
            "let id = fn x -> x in pair (id 1) (id true)",
            "let apply = fn f -> fn x -> f x in pair (apply (fn n -> n + 1) 41) (apply not true)",
            "let compose = fn f -> fn g -> fn x -> f (g x) in compose (fn n -> n + 1) (fn n -> n * 2) 5",
            "let compose = fn f -> fn g -> fn x -> f (g x) in compose",
            "let pair_swap = fn p -> pair (snd p) (fst p) in pair_swap",
            "let twice = fn f -> fn x -> f (f x) in twice twice (fn n -> n + 1) 0",
        ],
    ),
    (
        "3 · 递归",
        [
            "let rec fac = fn n -> if n == 0 then 1 else n * fac (n - 1) in fac 10",
            "let rec fib = fn n -> if n < 2 then n else fib (n - 1) + fib (n - 2) in fib 20",
            "let rec ack = fn m -> fn n -> if m == 0 then n + 1 else if n == 0 then ack (m - 1) 1 else ack (m - 1) (ack m (n - 1)) in ack 3 3",
        ],
    ),
    (
        "4 · 模式匹配",
        [
            "match 2 with | 0 -> 10 | 1 -> 20 | _ -> 30",
            "match (1, true) with | (x, true) -> x | (x, false) -> 0",
            "match [1, 2, 3] with | [] -> 0 | [x] -> x | x :: _ -> x * 100",
            "match 5 with | n when n > 3 -> 1 | _ -> 0",
            "let rec sum = fn xs -> match xs with | [] -> 0 | x :: xs -> x + sum xs in sum [1, 2, 3, 4, 5]",
            "match 3 with | 1 -> 0",
        ],
    ),
    (
        "5 · 代数数据类型",
        [
            "type Option a = None | Some a;\nlet map_opt = fn f -> fn o -> match o with | Some x -> Some (f x) | None -> None;\nmap_opt (fn n -> n * 2) (Some 21)",
            "type Option a = None | Some a;\nSome 1",
            "type Tree a = Leaf | Node (Tree a) a (Tree a);\nlet rec insert = fn x -> fn t -> match t with | Leaf -> Node Leaf x Leaf | Node l v r -> if x < v then Node (insert x l) v r else if x > v then Node l v (insert x r) else t;\nlet rec to_list = fn t -> match t with | Leaf -> [] | Node l v r -> append (to_list l) (cons v (to_list r));\nto_list (insert 3 (insert 1 (insert 2 (insert 4 Leaf))))",
        ],
    ),
    (
        "6 · 顶层定义与字节码",
        [
            "let id = fn x -> x;\nlet compose = fn f -> fn g -> fn x -> f (g x);\npair (id 1) (id true)",
            "let rec fac = fn n -> if n == 0 then 1 else n * fac (n - 1);\nfac 10",
        ],
    ),
    (
        "7 · 短路求值",
        [
            "false && (1 / 0 == 0)",
            "true || (1 / 0 == 0)",
            "true && (1 / 0 == 0)",
        ],
    ),
    (
        "8 · 类型错误",
        [
            "fn x -> x x",
            "if true then 1 else false",
            "1 + true",
            "match 1 with | true -> 0",
            "type Option a = None | Some a;\nmatch Some 1 with | Some x -> x | 2 -> 0",
        ],
    ),
    (
        "9 · 尾调用优化",
        [
            "let rec sum = fn n -> fn acc -> if n == 0 then acc else sum (n - 1) (acc + n) in sum 100000 0",
        ],
    ),
]


def run_demo() -> int:
    print(Style.bold("MiniML 2.0 演示"))
    print(Style.dim("字节码编译 · 栈式 VM · Hindley–Milner 类型推断 · 模式匹配 · ADT · 尾调用优化"))
    print()
    t0 = time.perf_counter()
    total = 0
    for title, snippets in DEMO:
        print(Style.bold(title))
        print(Style.dim("─" * 62))
        for src in snippets:
            print(Style.yellow(">>> ") + src)
            results = evaluate_source(src)
            for res in results:
                print_result(res)
                total += 1
            print()
    print(Style.dim(f"共执行 {total} 条语句，耗时 {time.perf_counter() - t0:.2f}s"))
    return 0


def self_test() -> int:
    good = [
        ("1 + 2 * 3", "int", "7"),
        ("let x = 10 in x * x", "int", "100"),
        ("let id = fn x -> x in id 42", "int", "42"),
        ("let id = fn x -> x in pair (id 1) (id true)", "(int, bool)", "(1, true)"),
        ("let id = fn x -> x in id id 7", "int", "7"),
        ("if 1 < 2 then 100 else 0", "int", "100"),
        ("(1 + 2, 3 * 4)", "(int, int)", "(3, 12)"),
        ("let k = fn x -> fn y -> x in k 1 true", "int", "1"),
        ("let p = pair 1 true in pair (fst p) (snd p)", "(int, bool)", "(1, true)"),
        ("let apply = fn f -> fn x -> f x in pair (apply (fn n -> n + 1) 41) (apply not true)", "(int, bool)", "(42, false)"),
        ("let compose = fn f -> fn g -> fn x -> f (g x) in compose (fn n -> n + 1) (fn n -> n * 2) 5", "int", "11"),
        ("let twice = fn f -> fn x -> f (f x) in twice twice (fn n -> n + 1) 0", "int", "4"),
        ("let rec fac = fn n -> if n == 0 then 1 else n * fac (n - 1) in fac 10", "int", "3628800"),
        ("let rec fib = fn n -> if n < 2 then n else fib (n - 1) + fib (n - 2) in fib 20", "int", "6765"),
        ("let rec ack = fn m -> fn n -> if m == 0 then n + 1 else if n == 0 then ack (m - 1) 1 else ack (m - 1) (ack m (n - 1)) in ack 3 3", "int", "61"),
        ("let rec map = fn f -> fn xs -> if isnil xs then nil else cons (f (head xs)) (map f (tail xs)) in map (fn n -> n * n) [1, 2, 3]", "[int]", "[1, 4, 9]"),
        ("let rec map = fn f -> fn xs -> if isnil xs then nil else cons (f (head xs)) (map f (tail xs)) in map", "('a -> 'b) -> ['a] -> ['b]", "<fun>"),
        ("let rec foldl = fn f -> fn acc -> fn xs -> if isnil xs then acc else foldl f (f acc (head xs)) (tail xs) in foldl (fn a -> fn b -> a + b) 0 [1, 2, 3, 4, 5]", "int", "15"),
        ("let rec len = fn xs -> if isnil xs then 0 else 1 + len (tail xs) in len", "['a] -> int", "<fun>"),
        ("let rec len = fn xs -> if isnil xs then 0 else 1 + len (tail xs) in len [true, false]", "int", "2"),
        ("let rec rev = fn xs -> fn acc -> if isnil xs then acc else rev (tail xs) (cons (head xs) acc) in rev [1, 2, 3] nil", "[int]", "[3, 2, 1]"),
        ("let rec sum = fn n -> fn acc -> if n == 0 then acc else sum (n - 1) (acc + n) in sum 100000 0", "int", "5000050000"),
        ("let rec sum = fn n -> if n == 0 then 0 else n + sum (n - 1) in sum 5000", "int", "12502500"),
        ("let compose = fn f -> fn g -> fn x -> f (g x) in compose", "('a -> 'b) -> ('c -> 'a) -> 'c -> 'b", "<fun>"),
        ("let rec map = fn f -> fn xs -> match xs with | [] -> [] | h :: t -> cons (f h) (map f t) in map (fn n -> n * 2) [1, 2, 3]", "[int]", "[2, 4, 6]"),
        ("match 0 with | 0 -> 10 | 1 -> 20 | _ -> 30", "int", "10"),
        ("match 2 with | 0 -> 10 | 1 -> 20 | _ -> 30", "int", "30"),
        ("match (1, true) with | (x, true) -> x | (x, false) -> 0", "int", "1"),
        ("match (1, true) with | (x, false) -> x | (x, true) -> x + 1", "int", "2"),
        ("match [] with | [] -> 1 | _ -> 0", "int", "1"),
        ("match [1, 2, 3] with | [] -> 0 | [x] -> x | x :: y :: z :: _ -> x + y + z", "int", "6"),
        ("match [1, 2, 3] with | [] -> 0 | [x] -> x | x :: _ -> x", "int", "1"),
        ("match ((1, 2), [true]) with | ((a, b), [true]) -> a + b | _ -> 0", "int", "3"),
        ("match 5 with | n when n > 3 -> 1 | _ -> 0", "int", "1"),
        ("match 2 with | n when n > 3 -> 1 | _ -> 0", "int", "0"),
        ("match true with | false -> 0 | true -> 1", "int", "1"),
        ("match 7 with | x when x < 5 -> 1 | x when x < 10 -> 2 | _ -> 3", "int", "2"),
        ("let rec sum = fn xs -> match xs with | [] -> 0 | x :: xs -> x + sum xs in sum [1, 2, 3, 4, 5]", "int", "15"),
        ("false && (1 / 0 == 0)", "bool", "false"),
        ("true || (1 / 0 == 0)", "bool", "true"),
        ("true && (1 == 1)", "bool", "true"),
        ("false || (1 == 2)", "bool", "false"),
        ("1 != 2", "bool", "true"),
        ("3 != 3", "bool", "false"),
        ("neg 5", "int", "-5"),
        ("abs (neg 5)", "int", "5"),
        ("mod 7 3", "int", "1"),
        ("mod (neg 7) 3", "int", "-1"),
        ("min 3 9", "int", "3"),
        ("max 3 9", "int", "9"),
        ("length [1, 2, 3]", "int", "3"),
        ("nth [1, 2, 3] 1", "int", "2"),
        ("append [1, 2] [3, 4]", "[int]", "[1, 2, 3, 4]"),
        ("range 1 5", "[int]", "[1, 2, 3, 4]"),
        ("range 5 1", "[int]", "[]"),
        ("let a = 1 in let f = fn b -> fn c -> fn d -> a + b + c + d in f 2 3 4", "int", "10"),
        ("let make = fn x -> fn y -> x + y in let add5 = make 5 in pair (add5 1) (add5 2)", "(int, int)", "(6, 7)"),
        ("let x = 1 in let x = x + 1 in x", "int", "2"),
        ("let x = 1 in let f = fn y -> x + y in let x = 10 in f 0", "int", "1"),
        ("let a = 1 in let b = 2 in let f = fn c -> a + b + c in let g = fn d -> f d + a in g 3", "int", "7"),
        ("type Option a = None | Some a;\nmatch Some 41 with | Some x -> x + 1 | None -> 0", "int", "42"),
        ("type Option a = None | Some a;\nmatch None with | Some x -> x | None -> 0", "int", "0"),
        ("type Option a = None | Some a;\nSome 1", "Option int", "Some 1"),
        ("type Option a = None | Some a;\nNone", "Option 'a", "None"),
        ("type List a = Nil | Cons a (List a);\nlet rec len = fn xs -> match xs with | Nil -> 0 | Cons h t -> 1 + len t in len (Cons 1 (Cons 2 (Cons 3 Nil)))", "int", "3"),
        ("type Tree a = Leaf | Node (Tree a) a (Tree a);\nlet rec insert = fn x -> fn t -> match t with | Leaf -> Node Leaf x Leaf | Node l v r -> if x < v then Node (insert x l) v r else if x > v then Node l v (insert x r) else t;\nlet rec to_list = fn t -> match t with | Leaf -> [] | Node l v r -> append (to_list l) (cons v (to_list r));\nto_list (insert 3 (insert 1 (insert 2 Leaf)))", "[int]", "[1, 2, 3]"),
        ("type Expr = Lit | Add Expr Expr | Mul Expr Expr;\nlet rec eval = fn e -> fn x -> match e with | Lit -> x | Add l r -> eval l x + eval r x | Mul l r -> eval l x * eval r x;\neval (Add (Mul Lit Lit) Lit) 10", "int", "110"),
        ("type Color = Red | Green | Blue;\nlet show = fn c -> match c with | Red -> 1 | Green -> 2 | Blue -> 3;\nshow Blue", "int", "3"),
        ("type Pair a b = MkPair a b;\nlet swap = fn p -> match p with | MkPair x y -> MkPair y x;\nmatch swap (MkPair 1 true) with | MkPair a b -> pair a b", "(bool, int)", "(true, 1)"),
        ("let id = fn x -> x;\npair (id 1) (id true)", "(int, bool)", "(1, true)"),
        ("let rec fac = fn n -> if n == 0 then 1 else n * fac (n - 1);\nfac 10", "int", "3628800"),
        ("let compose = fn f -> fn g -> fn x -> f (g x);\ncompose (fn n -> n + 1) (fn n -> n * 2) 5", "int", "11"),
        ("let x = 1; let y = 2; x + y", "int", "3"),
        ("let add = fn x -> fn y -> x + y;\nlet inc = add 1;\ninc 41", "int", "42"),
        ("let add = fn x -> fn y -> x + y;\nlet inc = add 1;\nlet dec = add (neg 1);\npair (inc 41) (dec 43)", "(int, int)", "(42, 42)"),
        ("let rec gcd = fn a -> fn b -> if b == 0 then a else gcd b (mod a b);\ngcd 48 18", "int", "6"),
        ("let rec map = fn f -> fn xs -> match xs with | [] -> [] | h :: t -> cons (f h) (map f t);\nlet rec filter = fn p -> fn xs -> match xs with | [] -> [] | h :: t -> if p h then cons h (filter p t) else filter p t;\nfilter (fn n -> n > 2) (map (fn n -> n * n) [1, 2, 3, 4])", "[int]", "[4, 9, 16]"),
        ("let make = fn k -> let rec go = fn n -> if n == 0 then k else go (n - 1) in go in make 7 5", "int", "7"),
        ("let rec keys = fn n -> if n == 0 then nil else cons n (keys (n - 1)) in keys 5", "[int]", "[5, 4, 3, 2, 1]"),
        ("match 1 with | x when x > 0 -> x | _ -> 0", "int", "1"),
        ("type Nat = Z | S Nat;\nlet rec add = fn a -> fn b -> match a with | Z -> b | S n -> S (add n b);\nlet rec to_int = fn n -> match n with | Z -> 0 | S k -> 1 + to_int k;\nto_int (add (S (S Z)) (S Z))", "int", "3"),
        ("type Option a = None | Some a;\nlet bind = fn o -> fn f -> match o with | None -> None | Some x -> f x;\nbind (Some 3) (fn x -> Some (x * 2))", "Option int", "Some 6"),
        ("let f = fn x -> x in f (fn y -> y) 3", "int", "3"),
        ("let compose = fn f -> fn g -> fn x -> f (g x);\nlet id = fn x -> x;\ncompose id id 9", "int", "9"),
        ("let rec loop = fn (n, acc) -> if n == 0 then acc else loop (n - 1, acc + n) in loop (100000, 0)", "int", "5000050000"),
        ("type Option a = None | Some a;\nmatch Some (Some 1) with | Some (Some x) -> x | _ -> 0", "int", "1"),
        ("type Option a = None | Some a;\nmatch [Some 1] with | [Some x] -> x | _ -> 0", "int", "1"),
        ("type Tree a = Leaf | Node (Tree a) a (Tree a);\nmatch Node (Node Leaf 1 Leaf) 2 Leaf with | Node (Node _ x _) y _ -> pair x y | _ -> pair 0 0", "(int, int)", "(1, 2)"),
        ("type Maybe a = Nothing | Just a;\nlet rec bind = fn m -> fn f -> match m with | Nothing -> Nothing | Just x -> f x in bind (Just 4) (fn n -> Just (n + 1))", "Maybe int", "Just 5"),
        ("type Box = Box (int -> int);\nmatch Box (fn x -> x + 1) with | Box f -> f 41", "int", "42"),
        ("type Option a = None | Some a;\nlet mk = fn o -> match o with | Some y -> (fn z -> y + z) | None -> (fn z -> z) in pair (mk (Some 10) 5) (mk None 7)", "(int, int)", "(15, 7)"),
        ("let f = fn x -> cons x in f 1 [2, 3]", "[int]", "[1, 2, 3]"),
        ("let f = fn x -> pair x in f 1 true", "(int, bool)", "(1, true)"),
        ("type Option a = None | Some a;\nSome (fn x -> x + 1)", "Option (int -> int)", "Some <fun>"),
        ("let (a, b) = pair 1 true in pair a b", "(int, bool)", "(1, true)"),
        ("let (a, b) = (1, 2) in let (c, d) = (a, b) in c + d", "int", "3"),
        ("let [x, y] = [3, 4] in x * y", "int", "12"),
        ("let _ = 100 in 1", "int", "1"),
        ("type Option a = None | Some a;\nlet Some x = Some 5 in x", "int", "5"),
        ("type Option a = None | Some a;\nlet Some x = Some 5 in x + 1", "int", "6"),
        ("(fn (a, b) -> a * b) (3, 4)", "int", "12"),
        ("(fn (a, b) -> a + b) (1, 2)", "int", "3"),
        ("let apply = fn (f, x) -> f x in apply (not, true)", "bool", "false"),
        ("let swap = fn (a, b) -> (b, a) in swap (1, true)", "(bool, int)", "(true, 1)"),
        ("let fst2 = fn (a, _) -> a in fst2 (7, 8)", "int", "7"),
        ("let rec sum = fn n -> fn acc -> if n == 0 then acc else sum (n - 1) (acc + n) in sum 100000 0", "int", "5000050000"),
    ]
    bad = [
        ("fn x -> x x", "type error"),
        ("if true then 1 else false", "type error"),
        ("1 + true", "type error"),
        ("let f = fn x -> x + 1 in f true", "type error"),
        ("let x = 1 in y", "type error"),
        ("1 +", "parse error"),
        ("1 $ 2", "lex error"),
        ("head nil", "runtime error"),
        ("1 / 0", "runtime error"),
        ("let rec x = x in x", "type error"),
        ("let rec f = 1 in f", "type error"),
        ("match 1 with | true -> 0", "type error"),
        ("match 1 with | x when 1 -> 0", "type error"),
        ("match 3 with | 1 -> 0", "runtime error"),
        ("match Some 1 with | Some x -> x", "type error"),
        ("match 1 with | (x, y) -> x", "type error"),
        ("match [1] with | x :: y :: _ -> x", "runtime error"),
        ("match 1 with | x :: xs -> x", "type error"),
        ("type T = foo", "parse error"),
        ("type Option a = None | Some a; type Option = B", "type error"),
        ("type T = A; type U = A", "type error"),
        ("type T = A; match 1 with | A -> 0", "type error"),
        ("type T = A | B; match A with | A x -> 0", "type error"),
        ("type Pair a = P a; P 1 2", "type error"),
        ("type Pair a = P a; match P 1 with | P x y -> x", "type error"),
        ("nth [1] 5", "runtime error"),
        ("[1, true]", "type error"),
        ("let (a, b) pair 1 2 in a", "parse error"),
        ("match 1 with -> 0", "parse error"),
        ("1 @ 2", "lex error"),
        ("let rec f = fn x -> x + 1 in f true", "type error"),
        ("let (a, b) = 1 in a", "type error"),
        ("type Option a = None | Some a; let Some x = None in x", "runtime error"),
        ("type Option a = None | Some a; let Some x y = Some 1 in x", "type error"),
        ("(fn (a, b) -> a) 1", "type error"),
        ("let (a, a) = (1, 2) in a", "type error"),
    ]

    passed = 0
    failed = 0

    def fail(msg: str) -> None:
        nonlocal failed
        failed += 1
        print(Style.red("FAIL " + msg))

    for src, want_t, want_v in good:
        res_list = evaluate_source(src)
        if not res_list:
            fail(f"[{src}] -> no results")
            continue
        badr = [r for r in res_list if not r.ok]
        last = res_list[-1]
        if not badr and last.type_str == want_t and last.value_str == want_v:
            passed += 1
        else:
            got = f"error: {last.error}" if not last.ok else f"{last.type_str} = {last.value_str}"
            fail(f"[{src}] -> expected {want_t} = {want_v}, got {got}")

    for src, want_kind in bad:
        res_list = evaluate_source(src)
        if res_list and res_list[-1].ok:
            fail(f"[{src}] -> expected {want_kind}, got ok")
            continue
        if not res_list:
            fail(f"[{src}] -> expected {want_kind}, got no result")
            continue
        errs = [r.error for r in res_list]
        if any(e is not None and e.kind == want_kind for e in errs):
            passed += 1
        else:
            got = res_list[-1].error.kind if res_list[-1].error else "ok"
            fail(f"[{src}] -> expected {want_kind}, got {got}")

    r = evaluate_source("let id = fn x -> x;\npair (id 1) (id true)")
    if (len(r) == 2 and r[0].ok and r[0].kind == "bind" and r[0].name == "id"
            and r[0].type_str == "'a -> 'a" and r[1].ok and r[1].value_str == "(1, true)"):
        passed += 1
    else:
        fail("[top-level let binding]")

    r = evaluate_source("type Option a = None | Some a")
    if (len(r) == 1 and r[0].ok and r[0].kind == "type"
            and r[0].decl_str == "type Option a = None | Some a"):
        passed += 1
    else:
        fail("[type declaration result]")

    r = evaluate_source("let rec foo = fn n -> if n == 0 then 1 else foo (n - 1);\nfoo 2")
    if len(r) == 2 and r[0].ok and r[0].kind == "bind" and r[1].ok and r[1].value_str == "1":
        passed += 1
    else:
        fail("[top-level let rec]")

    multi = evaluate_source("1 + 1; 2 + 2; 3 + 3")
    if len(multi) == 3 and all(x.ok for x in multi) and [x.value_str for x in multi] == ["2", "4", "6"]:
        passed += 1
    else:
        fail("[multiple statements]")

    r = evaluate_source("1 + 1 # comment\n")
    if len(r) == 1 and r[0].ok and r[0].value_str == "2":
        passed += 1
    else:
        fail("[line comment]")

    print(
        f"自检完成：{Style.green(str(passed) + ' 项通过')}，"
        f"{Style.red(str(failed) + ' 项失败') if failed else '0 项失败'}"
    )
    return 0 if failed == 0 else 1


def run_files(paths: list[str], show_disasm: bool = False) -> int:
    failed = False
    session = Session(show_disasm=show_disasm)
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                source = fh.read()
        except OSError as exc:
            print(Style.red(f"!! cannot read {path}: {exc}"))
            failed = True
            continue
        for res in evaluate_source(source, session):
            print_result(res)
            if not res.ok:
                failed = True
    return 1 if failed else 0


def repl(show_disasm: bool = False) -> int:
    print(Style.bold("MiniML 2.0") + Style.dim(" — 字节码 VM · HM 类型推断 · 模式匹配 · 尾调用"))
    print(Style.dim("输入表达式或定义（; 分隔），Ctrl-D 退出。"))
    print(Style.dim("例: let rec fac = fn n -> if n == 0 then 1 else n * fac (n - 1); fac 10"))
    print()
    session = Session(show_disasm=show_disasm)
    while True:
        try:
            line = input(Style.bold(">>> "))
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            continue
        line = line.strip()
        if not line:
            continue
        if line in (":q", ":quit", "quit", "exit"):
            break
        for res in evaluate_source(line, session):
            print_result(res)
    return 0


def main(argv: list[str]) -> int:
    args = argv[1:]
    color: Optional[bool] = None
    show_disasm = False
    mode = "repl"
    files: list[str] = []
    for a in args:
        if a == "--demo":
            mode = "demo"
        elif a == "--test":
            mode = "test"
        elif a == "--disasm":
            show_disasm = True
        elif a == "--color":
            color = True
        elif a == "--no-color":
            color = False
        elif a in ("-h", "--help"):
            print("usage: miniml.py [--demo|--test] [--disasm] [--color|--no-color] [file.ml ...]")
            return 0
        else:
            files.append(a)
            mode = "run"

    if color is None:
        Style.set(sys.stdout.isatty() and os.environ.get("NO_COLOR") is None)
    else:
        Style.set(color)

    sys.setrecursionlimit(20000)

    if mode == "demo":
        return run_demo()
    if mode == "test":
        return self_test()
    if mode == "run":
        return run_files(files, show_disasm)
    return repl(show_disasm)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
