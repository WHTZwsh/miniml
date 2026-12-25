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


KEYWORDS = {"let", "rec", "in", "fn", "if", "then", "else", "true", "false"}
TWO_CHAR_OPS = ("->", "==", "<=", ">=", "&&", "||")
ONE_CHAR_OPS = set("+-*/<>=(),[];")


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
class TupleLit:
    elements: tuple[Expr, ...]
    pos: Pos


@dataclass(slots=True)
class ListLit:
    elements: tuple[Expr, ...]
    pos: Pos


Expr = (
    IntLit | BoolLit | Var | BinOp | Fun | App | If | Let | TupleLit | ListLit
)


def _describe(tok: Token) -> str:
    if tok.kind == "EOF":
        return "end of input"
    return f"'{tok.value}'"


class Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.i = 0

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

    def parse(self) -> Expr:
        expr = self.parse_expr()
        if self.peek().kind != "EOF":
            tok = self.peek()
            raise ParseError(f"unexpected {_describe(tok)}", tok.pos)
        return expr

    def parse_expr(self) -> Expr:
        if self.check("KW", "let"):
            return self.parse_let()
        if self.check("KW", "if"):
            return self.parse_if()
        if self.check("KW", "fn"):
            return self.parse_fn()
        return self.parse_or()

    def parse_let(self) -> Expr:
        start = self.expect("KW", "let")
        rec_ = self.match("KW", "rec") is not None
        name_tok = self.expect("IDENT", what="identifier")
        self.expect("OP", "=")
        value = self.parse_expr()
        self.expect("KW", "in")
        body = self.parse_expr()
        return Let(name_tok.value, value, body, rec_, start.pos)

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
        params: list[Token] = []
        while self.check("IDENT"):
            params.append(self.advance())
        if not params:
            raise ParseError("expected a parameter name after 'fn'", self.peek().pos)
        self.expect("OP", "->")
        body = self.parse_expr()
        for p in reversed(params):
            body = Fun(p.value, body, start.pos)
        return body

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
            if tok.kind == "OP" and tok.value in ("==", "<", ">", "<=", ">="):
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
            elements: list[Expr] = []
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
    return out


class Scheme:
    __slots__ = ("vars", "type")

    def __init__(self, vars_: set | frozenset, type_: Type):
        self.vars = frozenset(vars_)
        self.type = type_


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
    return t


class TypeChecker:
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
        if isinstance(e, TupleLit):
            return TTuple(tuple(self.infer(x, env) for x in e.elements))
        if isinstance(e, ListLit):
            elem_t = fresh_var()
            for x in e.elements:
                unify(self.infer(x, env), elem_t)
            return TList(elem_t)
        raise TypeInferenceError("internal: unknown expression", getattr(e, "pos", None))

    def _infer_binop(self, e: BinOp, env: dict[str, Scheme]) -> Type:
        left_t = self.infer(e.left, env)
        right_t = self.infer(e.right, env)
        if e.op in ("+", "-", "*", "/"):
            unify(left_t, INT)
            unify(right_t, INT)
            return INT
        if e.op in ("==", "<", ">", "<=", ">="):
            unify(left_t, INT)
            unify(right_t, INT)
            return BOOL
        if e.op in ("&&", "||"):
            unify(left_t, BOOL)
            unify(right_t, BOOL)
            return BOOL
        raise TypeInferenceError(f"unknown operator '{e.op}'", e.pos)


class VClosure:
    __slots__ = ("param", "body", "env")

    def __init__(self, param: str, body: Expr, env: dict[str, Any]):
        self.param = param
        self.body = body
        self.env = env


class VBuiltin:
    __slots__ = ("name", "fn")

    def __init__(self, name: str, fn: Callable[[Any], Any]):
        self.name = name
        self.fn = fn


_UNBOUND = object()
_RECURSIVE = object()


def _trunc_div(a: int, b: int) -> int:
    if b == 0:
        raise EvalError("division by zero")
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _head(xs: list) -> Any:
    if not xs:
        raise EvalError("head of empty list")
    return xs[0]


def _tail(xs: list) -> list:
    if not xs:
        raise EvalError("tail of empty list")
    return list(xs[1:])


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


def evaluate(expr: Expr, env: dict[str, Any]) -> Any:
    while True:
        if isinstance(expr, IntLit):
            return expr.value
        if isinstance(expr, BoolLit):
            return expr.value
        if isinstance(expr, Var):
            val = env.get(expr.name, _UNBOUND)
            if val is _UNBOUND:
                raise EvalError(f"unbound variable '{expr.name}'", expr.pos)
            if val is _RECURSIVE:
                raise EvalError(
                    f"recursive binding '{expr.name}' used before it is defined",
                    expr.pos,
                )
            return val
        if isinstance(expr, BinOp):
            left = evaluate(expr.left, env)
            right = evaluate(expr.right, env)
            return _apply_binop(expr.op, left, right, expr.pos)
        if isinstance(expr, If):
            cond = evaluate(expr.cond, env)
            expr = expr.then_ if cond else expr.else_
            continue
        if isinstance(expr, Fun):
            return VClosure(expr.param, expr.body, env)
        if isinstance(expr, App):
            fn_val = evaluate(expr.fn, env)
            arg_val = evaluate(expr.arg, env)
            if isinstance(fn_val, VClosure):
                env = {**fn_val.env, fn_val.param: arg_val}
                expr = fn_val.body
                continue
            if isinstance(fn_val, VBuiltin):
                try:
                    return fn_val.fn(arg_val)
                except EvalError as exc:
                    if exc.pos is None:
                        exc.pos = expr.pos
                    raise
            raise EvalError("attempt to apply a non-function", expr.pos)
        if isinstance(expr, Let):
            if not expr.rec_:
                val = evaluate(expr.value, env)
                env = {**env, expr.name: val}
                expr = expr.body
                continue
            env2 = dict(env)
            env2[expr.name] = _RECURSIVE
            val = evaluate(expr.value, env2)
            env2[expr.name] = val
            env = env2
            expr = expr.body
            continue
        if isinstance(expr, TupleLit):
            return tuple(evaluate(x, env) for x in expr.elements)
        if isinstance(expr, ListLit):
            return [evaluate(x, env) for x in expr.elements]
        raise EvalError("internal: unknown expression", getattr(expr, "pos", None))


def format_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, tuple):
        return "(" + ", ".join(format_value(x) for x in v) + ")"
    if isinstance(v, list):
        return "[" + ", ".join(format_value(x) for x in v) + "]"
    if isinstance(v, (VClosure, VBuiltin)):
        return "<fun>"
    return str(v)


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
    binary("<", INT, INT, BOOL, operator.lt)
    binary(">", INT, INT, BOOL, operator.gt)
    binary("<=", INT, INT, BOOL, operator.le)
    binary(">=", INT, INT, BOOL, operator.ge)

    unary("not", TFun(BOOL, BOOL), lambda x: not x)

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
    tenv["nil"] = Scheme({a}, TList(a))
    venv["nil"] = []

    return tenv, venv


@dataclass(slots=True)
class Result:
    ok: bool
    type_str: str = ""
    value_str: str = ""
    error: Optional[MiniMLError] = None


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


def _eval_statement(tokens: list[Token]) -> Result:
    try:
        expr = Parser(tokens).parse()
        tenv, venv = build_global_env()
        static_type = TypeChecker().infer(expr, tenv)
        value = evaluate(expr, venv)
    except MiniMLError as exc:
        return Result(ok=False, error=exc)
    return Result(
        ok=True,
        type_str=format_type(static_type),
        value_str=format_value(value),
    )


def evaluate_source(source: str) -> list[Result]:
    results: list[Result] = []
    try:
        tokens = tokenize(source)
    except LexError as exc:
        return [Result(ok=False, error=exc)]
    for stmt in split_statements(tokens):
        results.append(_eval_statement(stmt))
    return results


def print_result(res: Result) -> None:
    if res.ok:
        print(
            f"{Style.bold('val it')} : {Style.cyan(res.type_str)}"
            f" = {Style.green(res.value_str)}"
        )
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
        "4 · 列表与多态函数",
        [
            "let rec map = fn f -> fn xs -> if isnil xs then nil else cons (f (head xs)) (map f (tail xs)) in map (fn n -> n * n) [1, 2, 3, 4, 5]",
            "let rec map = fn f -> fn xs -> if isnil xs then nil else cons (f (head xs)) (map f (tail xs)) in map",
            "let rec foldl = fn f -> fn acc -> fn xs -> if isnil xs then acc else foldl f (f acc (head xs)) (tail xs) in foldl (fn a -> fn b -> a + b) 0 [1, 2, 3, 4, 5]",
            "let rec len = fn xs -> if isnil xs then 0 else 1 + len (tail xs) in len",
            "let rec rev = fn xs -> fn acc -> if isnil xs then acc else rev (tail xs) (cons (head xs) acc) in rev [1, 2, 3] nil",
        ],
    ),
    (
        "5 · 类型错误（Hindley–Milner 自动发现）",
        [
            "fn x -> x x",
            "if true then 1 else false",
            "1 + true",
            "let f = fn x -> x + 1 in f true",
        ],
    ),
    (
        "6 · 尾调用优化",
        [
            "let rec sum = fn n -> fn acc -> if n == 0 then acc else sum (n - 1) (acc + n) in sum 100000 0",
        ],
    ),
]


def run_demo() -> int:
    print(Style.bold("MiniML 演示"))
    print(Style.dim("Hindley–Milner 类型推断 · 尾调用优化 · 闭包 · 多态"))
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
    print(Style.dim(f"共执行 {total} 条表达式，耗时 {time.perf_counter() - t0:.2f}s"))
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
        ("let compose = fn f -> fn g -> fn x -> f (g x) in compose", "('a -> 'b) -> ('c -> 'a) -> 'c -> 'b", "<fun>"),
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
        ("let rec x = x in x", "runtime error"),
    ]

    passed = 0
    failed = 0

    for src, want_t, want_v in good:
        res_list = evaluate_source(src)
        if len(res_list) != 1:
            print(Style.red(f"FAIL [{src}] -> 期望 1 条结果，得到 {len(res_list)}"))
            failed += 1
            continue
        res = res_list[0]
        if res.ok and res.type_str == want_t and res.value_str == want_v:
            passed += 1
        else:
            failed += 1
            got = f"type={res.type_str!r} value={res.value_str!r}" if res.ok else f"error: {res.error}"
            print(Style.red(f"FAIL [{src}] -> 期望 {want_t} = {want_v}，实际 {got}"))

    for src, want_kind in bad:
        res_list = evaluate_source(src)
        if len(res_list) == 1 and not res_list[0].ok and res_list[0].error is not None \
                and res_list[0].error.kind == want_kind:
            passed += 1
        else:
            failed += 1
            got = "ok" if (res_list and res_list[0].ok) else (
                res_list[0].error.kind if res_list and res_list[0].error else "no result"
            )
            print(Style.red(f"FAIL [{src}] -> 期望 {want_kind}，实际 {got}"))

    multi = evaluate_source("1 + 1; 2 + 2; 3 + 3")
    if len(multi) == 3 and all(r.ok for r in multi) and [r.value_str for r in multi] == ["2", "4", "6"]:
        passed += 1
    else:
        failed += 1
        print(Style.red("FAIL [多语句切分]"))

    print(f"自检完成：{Style.green(str(passed) + ' 项通过')}，"
          f"{Style.red(str(failed) + ' 项失败') if failed else '0 项失败'}")
    return 0 if failed == 0 else 1


def run_files(paths: list[str]) -> int:
    failed = False
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                source = fh.read()
        except OSError as exc:
            print(Style.red(f"!! cannot read {path}: {exc}"))
            failed = True
            continue
        for res in evaluate_source(source):
            print_result(res)
            if not res.ok:
                failed = True
    return 1 if failed else 0


def repl() -> int:
    print(Style.bold("MiniML") + Style.dim(" — Hindley–Milner 类型推断 + 尾调用优化"))
    print(Style.dim("输入表达式后回车；Ctrl-D 退出。多个表达式可用 ; 分隔。"))
    print(Style.dim("例: let rec fac = fn n -> if n == 0 then 1 else n * fac (n - 1) in fac 10"))
    print()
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
        for res in evaluate_source(line):
            print_result(res)
    return 0


def main(argv: list[str]) -> int:
    args = argv[1:]
    color: Optional[bool] = None
    mode = "repl"
    files: list[str] = []
    for a in args:
        if a == "--demo":
            mode = "demo"
        elif a == "--test":
            mode = "test"
        elif a == "--color":
            color = True
        elif a == "--no-color":
            color = False
        elif a in ("-h", "--help"):
            print("usage: miniml.py [--demo|--test] [--color|--no-color] [file.ml ...]")
            return 0
        else:
            files.append(a)
            mode = "run"

    if color is None:
        Style.set(sys.stdout.isatty() and os.environ.get("NO_COLOR") is None)
    else:
        Style.set(color)

    sys.setrecursionlimit(10000)

    if mode == "demo":
        return run_demo()
    if mode == "test":
        return self_test()
    if mode == "run":
        return run_files(files)
    return repl()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
