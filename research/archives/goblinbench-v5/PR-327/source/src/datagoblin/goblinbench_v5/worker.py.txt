"""Private bounded worker for a deliberately restricted Python expression language.

Called using Python -I in an empty directory with no inherited API credentials.
This is a small language boundary, not a sandbox for arbitrary Python programs.
The policy cannot import, use attributes, call user functions, or access files.
POSIX resource limits are required. Full repository runs need an OS container.
"""

from __future__ import annotations

import ast
import json
import sys

SAFE_CALLS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}
ALLOWED = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.For,
    ast.If,
    ast.Expr,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.keyword,
    ast.Subscript,
    ast.Slice,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)


def validate(source: str) -> ast.Module:
    if len(source.encode()) > 16_384:
        raise ValueError("source_too_large")
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "solve":
        raise ValueError("one_solve_function_required")
    fn = tree.body[0]
    if (
        len(fn.args.args) != 1
        or fn.args.vararg
        or fn.args.kwarg
        or fn.args.defaults
        or fn.decorator_list
        or fn.args.posonlyargs
        or fn.args.kwonlyargs
        or fn.args.kw_defaults
        or fn.returns
    ):
        raise ValueError("one_plain_argument_required")
    nodes = list(ast.walk(tree))
    if len(nodes) > 3000 or sum(isinstance(n, ast.FunctionDef) for n in nodes) != 1:
        raise ValueError("program_too_large_or_nested_function")
    for node in nodes:
        if not isinstance(node, ALLOWED):
            raise ValueError("syntax_not_allowed:" + type(node).__name__)
        if isinstance(node, ast.Name) and (
            node.id.startswith("_") or (isinstance(node.ctx, ast.Store) and node.id in SAFE_CALLS)
        ):
            raise ValueError("name_not_allowed")
        if isinstance(node, ast.arg) and (node.arg.startswith("_") or node.arg in SAFE_CALLS or node.annotation):
            raise ValueError("argument_not_allowed")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in SAFE_CALLS):
            raise ValueError("call_not_allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)) and len(node.value) > 4096:
            raise ValueError("constant_too_large")
    return tree


def main() -> int:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
        resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        request = json.loads(sys.stdin.buffer.read(262_145))
        tree = validate(request["source"])
        namespace = {"__builtins__": SAFE_CALLS}
        exec(compile(tree, "candidate.py", "exec"), namespace)
        outputs = []
        for case in request["cases"]:
            try:
                result = namespace["solve"](case)
                json.dumps(result, allow_nan=False)
                outputs.append({"value": result})
            except Exception as exc:
                outputs.append({"error": type(exc).__name__})
        print(json.dumps({"outputs": outputs}, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"worker_error": type(exc).__name__}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
