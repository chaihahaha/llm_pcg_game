"""A deliberately small, AST-validated expression sandbox.

The model is allowed to monkey-patch the running game: it hands us a lambda
(``lambda ctx: ...``) which we compile once and call at a hook point.  That is
powerful and therefore fenced in:

* no attribute access to anything starting with ``_`` (so no ``__class__`` /
  ``__globals__`` escapes),
* no imports, no ``eval``/``exec``/``open``/``getattr``, no ``while``,
* names resolve only to an explicit whitelist of pure builtins plus ``ctx``,
* method calls are limited to pure string/list/dict methods (``format`` is
  banned because its field syntax can read dunder attributes behind the AST's
  back and pad megabytes in one call),
* multiplication/addition/modulo are rewritten to size-checked helpers,
* comprehensions are single-level and count against a per-call step budget,
* statement patches get a loop/call step budget.

This is a content sandbox, not a security boundary against a determined
adversary with local code execution; it is meant to keep a language model from
accidentally (or "artistically") corrupting or hanging the game.
"""
from __future__ import annotations

import ast
import copy
import math
import threading
from typing import Any, Callable, Dict, Optional

MAX_EXPR_CHARS = 1200
MAX_AST_NODES = 220
MAX_CODE_CHARS = 3000
MAX_CODE_NODES = 400
MAX_INT_LITERAL = 10 ** 6
MAX_SEQ_LEN = 4096
MAX_NUM_VALUE = 10 ** 12
MAX_EXPR_STEPS = 5000
MAX_CODE_STEPS = 20000


class SandboxError(ValueError):
    pass


_RAW_SAFE_FUNCS: Dict[str, Any] = {
    "len": len, "int": int, "float": float, "str": str, "bool": bool,
    "abs": abs, "min": min, "max": max, "round": round, "sorted": sorted,
    "sum": sum, "any": any, "all": all, "list": list, "dict": dict,
    "tuple": tuple, "set": set, "reversed": reversed, "enumerate": enumerate,
    "zip": zip,
}
# populated at the bottom of the runtime-guard section with outcome checks
SAFE_FUNCS: Dict[str, Any] = {}

SAFE_METHODS = frozenset({
    "lower", "upper", "strip", "lstrip", "rstrip", "replace", "split", "join",
    "startswith", "endswith", "count", "get", "keys", "values",
    "items", "index", "find", "title", "capitalize", "isdigit", "isalpha",
})

_ALLOWED_NODES = (
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Del,
    ast.Tuple, ast.List,
    ast.Dict, ast.Set, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.IfExp, ast.Subscript, ast.Slice, ast.Attribute, ast.Call, ast.Lambda,
    ast.arguments, ast.arg, ast.ListComp, ast.SetComp, ast.DictComp,
    ast.GeneratorExp, ast.comprehension, ast.JoinedStr, ast.FormattedValue,
    ast.keyword,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Is, ast.IsNot,
)
_ALLOWED_TYPES = tuple(_ALLOWED_NODES)
_CONST_TYPES = (str, int, float, bool, type(None))
_COMP_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _check_common(node: ast.AST) -> Optional[str]:
    """Checks shared by hook expressions and statement patches."""
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("_") or node.attr not in SAFE_METHODS:
            return f"不允许的属性：{node.attr}"
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, _CONST_TYPES):
            return f"不允许的常量类型：{type(node.value).__name__}"
        if isinstance(node.value, int) and not isinstance(node.value, bool) \
                and abs(node.value) > MAX_INT_LITERAL:
            return "整数常量过大（防止一次分配大量内存）"
    if isinstance(node, ast.Pow):
        return "不允许幂运算（防止 10**9 这类爆炸）"
    if isinstance(node, (ast.LShift, ast.RShift)):
        return "不允许位移运算（防止一次分配大量内存）"
    if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
        return "不允许 f-string 格式宽度说明（防止一次分配大量内存）"
    if isinstance(node, _COMP_NODES):
        if len(node.generators) != 1:
            return "推导式只允许单层循环（不支持多重 for）"
    return None


def _validate(tree: ast.AST, source: str) -> Optional[str]:
    if len(source) > MAX_EXPR_CHARS:
        return f"表达式过长（>{MAX_EXPR_CHARS} 字符）"
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        return "表达式过于复杂"
    comp_count = 0
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_TYPES):
            return f"不允许的语法：{type(node).__name__}"
        if isinstance(node, ast.Name):
            if node.id not in SAFE_FUNCS and node.id not in ("ctx", "True", "False", "None"):
                return f"不允许的名字：{node.id}"
        if isinstance(node, _COMP_NODES):
            comp_count += 1
            if comp_count > 1:
                return "不允许嵌套推导式"
        common = _check_common(node)
        if common:
            return common
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id not in SAFE_FUNCS:
                return f"不允许调用：{func.id}"
            if not isinstance(func, (ast.Name, ast.Attribute, ast.Lambda, ast.Subscript)):
                return "不允许的调用形式"
    return None


# ---------------------------------------------------------------- runtime guards

_budget = threading.local()


def _budget_stack():
    stack = getattr(_budget, "stack", None)
    if stack is None:
        stack = []
        _budget.stack = stack
    return stack


def _push_budget(limit: int) -> None:
    _budget_stack().append([int(limit), 0])


def _pop_budget() -> None:
    stack = _budget_stack()
    if stack:
        stack.pop()


def _budget_tick() -> None:
    stack = _budget_stack()
    if not stack:
        return
    frame = stack[-1]
    frame[1] += 1
    if frame[1] > frame[0]:
        raise SandboxError("执行步数过多（疑似死循环或过大计算），已中止")


def _tick_value(value: Any) -> Any:
    _budget_tick()
    return value


def _num_result(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise SandboxError("数值溢出")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if abs(value) > MAX_NUM_VALUE:
            raise SandboxError("数值过大")
    return value


def _finalize(value: Any) -> Any:
    """Check any value crossing out of the sandbox (call result/return)."""
    if value is None or isinstance(value, (bool, str)):
        if isinstance(value, str) and len(value) > MAX_SEQ_LEN:
            raise SandboxError("结果过大（防止一次分配大量内存）")
        return value
    if isinstance(value, (str, list, tuple, dict, set)) and len(value) > MAX_SEQ_LEN:
        raise SandboxError("结果过大（防止一次分配大量内存）")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _num_result(value)
    return value


def _wrap_builtin(fn: Callable) -> Callable:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return _finalize(fn(*args, **kwargs))
    wrapped.__name__ = getattr(fn, "__name__", "builtin")
    return wrapped


SAFE_FUNCS.update({name: _wrap_builtin(fn) for name, fn in _RAW_SAFE_FUNCS.items()})

# kept for internal compatibility: the stronger outcome check
_cap_value = _finalize


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, complex)


def _safe_mult(a: Any, b: Any) -> Any:
    if _is_num(a) and _is_num(b):
        return _num_result(a * b)
    if isinstance(a, (str, list, tuple)) and isinstance(b, int) and not isinstance(b, bool):
        seq, n = a, b
    elif isinstance(b, (str, list, tuple)) and isinstance(a, int) and not isinstance(a, bool):
        seq, n = b, a
    else:
        raise SandboxError("不支持的乘法类型（只允许数字或序列×整数）")
    if n < 0:
        return seq[:0] * 0 if isinstance(seq, (list, tuple)) else ""
    if len(seq) * n > MAX_SEQ_LEN:
        raise SandboxError("序列过长（防止一次分配大量内存）")
    return seq * n


def _safe_add(a: Any, b: Any) -> Any:
    if _is_num(a) and _is_num(b):
        return _num_result(a + b)
    if isinstance(a, str) and isinstance(b, str):
        if len(a) + len(b) > MAX_SEQ_LEN:
            raise SandboxError("字符串过长（防止一次分配大量内存）")
        return a + b
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        if len(a) + len(b) > MAX_SEQ_LEN:
            raise SandboxError("序列过长（防止一次分配大量内存）")
        return a + b
    raise SandboxError("不支持的加法类型")


def _safe_sub(a: Any, b: Any) -> Any:
    if _is_num(a) and _is_num(b):
        return _num_result(a - b)
    raise SandboxError("不支持的减法类型")


def _safe_div(a: Any, b: Any) -> Any:
    if _is_num(a) and _is_num(b):
        if b == 0:
            raise SandboxError("除数不能为零")
        return _num_result(a / b)
    raise SandboxError("不支持的除法类型")


def _safe_floordiv(a: Any, b: Any) -> Any:
    if _is_num(a) and _is_num(b):
        if b == 0:
            raise SandboxError("除数不能为零")
        return _num_result(a // b)
    raise SandboxError("不支持的整除类型")


def _safe_mod(a: Any, b: Any) -> Any:
    if isinstance(a, str):
        # '%1000000s' % x is another formatting-width footgun
        raise SandboxError("不允许字符串 % 格式化")
    if _is_num(a) and _is_num(b):
        if b == 0:
            raise SandboxError("除数不能为零")
        return _num_result(a % b)
    raise SandboxError("不支持取模的类型")


def _safe_method(obj: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    if name not in SAFE_METHODS or name.startswith("_"):
        raise SandboxError(f"不允许的方法：{name}")
    # pre-check methods that can multiply the size of their input in one C call
    if name == "replace" and isinstance(obj, str) and len(args) >= 2:
        old, repl = args[0], args[1]
        if isinstance(old, str) and isinstance(repl, str):
            count = args[2] if len(args) >= 3 else -1
            if isinstance(count, int):
                hits = obj.count(old) if old else len(obj) + 1
                if count >= 0:
                    hits = min(hits, count)
                if len(obj) + hits * max(0, len(repl) - len(old)) > MAX_SEQ_LEN:
                    raise SandboxError("替换结果过长（防止一次分配大量内存）")
    if name == "join" and isinstance(obj, str) and args:
        try:
            items = list(args[0])
        except TypeError:
            items = None
        if items is not None:
            if not all(isinstance(x, str) for x in items):
                raise SandboxError("join 需要字符串序列")
            total = sum(len(x) for x in items) + len(obj) * max(0, len(items) - 1)
            if total > MAX_SEQ_LEN:
                raise SandboxError("拼接结果过长（防止一次分配大量内存）")
            args = (items,)
    try:
        meth = getattr(obj, name)
    except AttributeError as exc:
        raise SandboxError(f"对象没有方法：{name}") from exc
    if not callable(meth):
        raise SandboxError(f"不是可调用方法：{name}")
    return _finalize(meth(*args, **kwargs))


class _SafeTransformer(ast.NodeTransformer):
    """Rewrite arithmetic/method calls/comprehensions to guarded helpers."""

    @staticmethod
    def _call(name: str, args: list, node: ast.AST) -> ast.AST:
        return ast.copy_location(
            ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=args, keywords=[]), node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        helpers = {
            ast.Add: "__add", ast.Sub: "__sub", ast.Mult: "__mul",
            ast.Div: "__div", ast.FloorDiv: "__floordiv", ast.Mod: "__mod",
        }
        helper = helpers.get(type(node.op))
        if helper:
            return self._call(helper, [node.left, node.right], node)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        """Lower ``x += y`` / ``s *= n`` to guarded assignment.

        AugAssign used to slip past the BinOp rewriter entirely: ``s += s`` in
        a loop doubled a string until the process ran out of memory.
        """
        self.generic_visit(node)
        helpers = {
            ast.Add: "__add", ast.Sub: "__sub", ast.Mult: "__mul",
            ast.Div: "__div", ast.FloorDiv: "__floordiv", ast.Mod: "__mod",
        }
        helper = helpers.get(type(node.op))
        if not helper:
            return node
        target = copy.deepcopy(node.target)
        target.ctx = ast.Load()
        value = self._call(helper, [target, node.value], node)
        new = ast.Assign(targets=[node.target], value=value)
        return ast.copy_location(new, node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute):
            args = [node.func.value, ast.Constant(value=node.func.attr)] + list(node.args)
            new = ast.Call(func=ast.Name(id="__method", ctx=ast.Load()),
                           args=args, keywords=node.keywords)
            return ast.copy_location(new, node)
        return node

    def _tick_expr(self, expr: ast.expr) -> ast.AST:
        return ast.copy_location(
            ast.Call(func=ast.Name(id="__tick", ctx=ast.Load()), args=[expr], keywords=[]), expr)

    def _visit_comp(self, node: ast.AST) -> ast.AST:
        self.generic_visit(node)
        if hasattr(node, "elt"):
            node.elt = self._tick_expr(node.elt)
        if hasattr(node, "key"):
            node.key = self._tick_expr(node.key)
        for gen in node.generators:
            gen.ifs = [self._tick_expr(cond) for cond in gen.ifs]
        return node

    visit_ListComp = _visit_comp
    visit_SetComp = _visit_comp
    visit_DictComp = _visit_comp
    visit_GeneratorExp = _visit_comp


class _LoopInstrumenter(ast.NodeTransformer):
    """Add a budget tick at the start of every loop/function body."""

    @staticmethod
    def _tick_stmt() -> ast.Expr:
        return ast.Expr(value=ast.Call(
            func=ast.Name(id="__budget", ctx=ast.Load()), args=[], keywords=[]))

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body = [self._tick_stmt()] + list(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = [self._tick_stmt()] + list(node.body)
        return node


_INTERNAL_ENV = {
    "__mul": _safe_mult, "__add": _safe_add, "__sub": _safe_sub,
    "__div": _safe_div, "__floordiv": _safe_floordiv, "__mod": _safe_mod,
    "__method": _safe_method, "__tick": _tick_value,
}


def guard_callable(fn: Callable) -> Callable:
    """Wrap a sandbox-created callable so each invocation has a fresh budget."""
    if getattr(fn, "_sandbox_guarded", False):
        return fn

    def guarded(ctx: Any) -> Any:
        _push_budget(MAX_EXPR_STEPS)
        try:
            return _finalize(fn(ctx))
        finally:
            _pop_budget()

    guarded._sandbox_guarded = True  # type: ignore[attr-defined]
    return guarded


def compile_hook(expr: str) -> Callable[[Dict[str, Any]], Any]:
    """Compile ``lambda ctx: ...`` (or a bare expression) into a callable.

    A bare expression is wrapped as ``lambda ctx: (expr)`` so callers always
    get the same calling convention.  Raises ``SandboxError`` on rejection.
    """
    if not expr or not expr.strip():
        raise SandboxError("空表达式")
    src = expr.strip()
    try:
        src.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SandboxError("表达式包含非法 Unicode 字符") from exc
    if not src.startswith("lambda"):
        src = f"lambda ctx: ({src})"
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as exc:
        raise SandboxError(f"语法错误：{exc.msg}") from exc
    err = _validate(tree, src)
    if err:
        raise SandboxError(err)
    tree = _SafeTransformer().visit(tree)
    ast.fix_missing_locations(tree)
    code = compile(tree, "<patch>", "eval")
    # safe builtins must live in *globals*: a lambda's body resolves names
    # through __globals__, not through the locals passed to eval()
    env: Dict[str, Any] = {"__builtins__": {}}
    env.update(SAFE_FUNCS)
    env.update(_INTERNAL_ENV)
    env["ctx"] = {}
    fn = eval(code, env)  # noqa: S307 - AST-validated above
    if not callable(fn):
        raise SandboxError("表达式不是可调用对象")
    return guard_callable(fn)


def eval_expr(expr: str, ctx: Optional[Dict[str, Any]] = None) -> Any:
    """One-shot evaluation (used for rule values)."""
    return compile_hook(expr)(ctx or {})


# --------------------------------------------------------------------------- exec tier

_ALLOWED_STMTS = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.If, ast.For,
    ast.FunctionDef, ast.Return, ast.Pass, ast.Break, ast.Continue,
    ast.Store, ast.Del,
)

# Deliberately absent: While, With, Import, ImportFrom, ClassDef, Global,
# Nonlocal, Raise, Try, Assert, Delete, Yield, Await, AsyncFunctionDef, Match.
_FORBIDDEN_STMTS = {
    "While": "while 循环可能永不结束",
    "Import": "不允许导入模块",
    "ImportFrom": "不允许导入模块",
    "With": "不允许 with",
    "ClassDef": "不允许定义类",
    "Global": "不允许 global",
    "Nonlocal": "不允许 nonlocal",
    "Raise": "不允许 raise",
    "Try": "不允许 try",
    "Assert": "不允许 assert",
    "Delete": "不允许 del",
    "Yield": "不允许 yield",
    "Await": "不允许 await",
    "AsyncFunctionDef": "不允许 async",
}


def validate_code(source: str, extra_names: Optional[set] = None) -> Optional[str]:
    """Return an error string, or None if the statement-level patch is allowed.

    ``extra_names`` are the identifiers the caller injects (e.g. ``{"api"}``);
    nothing else can be referenced by name.
    """
    extra_names = extra_names or set()
    try:
        source.encode("utf-8")
    except UnicodeEncodeError:
        return "代码包含非法 Unicode 字符"
    if len(source) > MAX_CODE_CHARS:
        return f"代码过长（>{MAX_CODE_CHARS} 字符）"
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return f"语法错误：{exc.msg}"
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_CODE_NODES:
        return "代码过于复杂"
    # names the patch binds itself are fair game to read
    bound = set()
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
    comp_count = 0
    for node in nodes:
        name = type(node).__name__
        if name in _FORBIDDEN_STMTS:
            return _FORBIDDEN_STMTS[name]
        if isinstance(node, ast.Module):
            continue
        is_stmt = isinstance(node, ast.stmt)
        if is_stmt and not isinstance(node, _ALLOWED_STMTS):
            return f"不允许的语句：{name}"
        if not is_stmt and not isinstance(node, _ALLOWED_TYPES):
            return f"不允许的语法：{name}"
        if isinstance(node, _COMP_NODES):
            comp_count += 1
            if comp_count > 1:
                return "不允许嵌套推导式"
        common = _check_common(node)
        if common:
            return common
        # only *reads* are restricted; assignment targets are local variables
        if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                and node.id not in SAFE_FUNCS and node.id != "ctx"
                and node.id not in extra_names and node.id not in bound):
            return f"不允许的名字：{node.id}"
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "api"):
            return "不允许通过属性访问 api，请用 api['...'] 下标"
        if isinstance(node, ast.Call):
            func = node.func
            # Names may be locally defined functions (the patch's own `def`s) or
            # whitelisted builtins; subscripts are how the injected api is
            # reached.  There is no route from either to anything dangerous
            # because the namespace has no builtins and no imports.
            if not isinstance(func, (ast.Name, ast.Attribute, ast.Lambda, ast.Subscript)):
                return "不允许的调用形式"
    if not isinstance(tree, ast.Module):
        return "顶层必须是代码块"
    return None


def exec_patch(source: str, names: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run a statement-level patch in a locked-down namespace.

    Like :func:`compile_hook`, but for ``exec``: the model can use assignments,
    ``def``/``if``/``for`` and local variables.  There is no ``while``, no
    ``import``, no dunder access and no builtins beyond the pure whitelist, so
    a patch cannot reach the filesystem, network or process state.  Loops and
    calls are bounded by a step budget so a patch cannot hang the game.

    Returns the resulting namespace (so callers can pick up ``def``-ed helpers).
    """
    err = validate_code(source, extra_names=set(names or {}))
    if err:
        raise SandboxError(err)
    tree = ast.parse(source, mode="exec")
    tree = _SafeTransformer().visit(tree)
    tree = _LoopInstrumenter().visit(tree)
    ast.fix_missing_locations(tree)
    code = compile(tree, "<patch>", "exec")
    namespace: Dict[str, Any] = {"__builtins__": {}, "ctx": {}}
    namespace.update(SAFE_FUNCS)
    namespace.update(_INTERNAL_ENV)
    namespace["__budget"] = _budget_tick
    if names:
        namespace.update(names)
    _push_budget(MAX_CODE_STEPS)
    try:
        exec(code, namespace)  # noqa: S102 - AST-validated above
    finally:
        _pop_budget()
    return namespace
