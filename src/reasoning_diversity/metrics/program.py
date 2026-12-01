"""Меры разнообразия программ — переводов решений в Python (H1, code_translation.py).

- ``tree_edit_diversity`` — как структурное разнообразие в DRY-SFT (Fithian et al.,
  arXiv 2609.31688): среднее по парам расстояние правки деревьев Чжана–Шаши между AST,
  делённое на размер самого большого дерева задачи. Узел — тип узла AST: имена, значения
  констант и комментарии не важны. Чего в статье нет (парсер, абстракция имён, реализация)
  и кода авторов нет — выбрано здесь; расстояние считает ``edist`` (Cython);
- ``signature_diversity`` — своя грубая мера метода: множество вызванных функций
  (``solve``, ``factor``, ``range``...) и управляющих конструкций (цикл, рекурсия, перебор),
  попарный Jaccard.

Мера DivAlgo (Vendi по эмбеддингам кода) — ``CodeVendi`` в diversity.py.
"""

import ast
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from itertools import combinations

import numpy as np
from edist.ted import standard_ted  # ty: ignore[unresolved-import] — расширение Cython

Tree = tuple[list[str], list[list[int]]]


def ast_tree(code: str) -> Tree | None:
    """AST как (метки узлов в прямом обходе, списки детей); None — не разбирается.

    Метка — тип узла. Контекст загрузки/записи (``Load``, ``Store``) не считается узлом.
    """
    try:
        root = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    labels: list[str] = []
    children: list[list[int]] = []
    stack: list[tuple[ast.AST, int]] = [(root, -1)]
    while stack:  # прямой обход без рекурсии: глубокие выражения не упираются в лимит
        node, parent = stack.pop()
        index = len(labels)
        labels.append(type(node).__name__)
        children.append([])
        if parent >= 0:
            children[parent].append(index)
        kids = [c for c in ast.iter_child_nodes(node) if not isinstance(c, ast.expr_context)]
        stack.extend((kid, index) for kid in reversed(kids))
    return labels, children


def tree_edit_diversity(codes: Sequence[str]) -> float:
    """Среднее по парам расстояние правки AST / размер самого большого дерева (DRY-SFT).

    Returns:
        Значение в [0, 1]; nan, если разобранных программ меньше двух.
    """
    trees = [t for t in (ast_tree(code) for code in codes) if t is not None]
    if len(trees) < 2:
        return float("nan")
    largest = max(len(labels) for labels, _ in trees)
    distances = [standard_ted(*a, *b) for a, b in combinations(trees, 2)]
    return float(np.mean(distances) / largest)


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def signature(code: str) -> set[str] | None:
    """Вызванные функции и управляющие конструкции программы; None — не разбирается.

    ``print`` не считается (есть во всех программах); рекурсия — вызов функции из её же тела.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return _signature_features(ast.walk(tree), _call_name)


def _signature_features(
    nodes: Iterable[ast.AST], call_name: Callable[[ast.Call], str | None]
) -> set[str]:
    features = set()
    for node in nodes:
        if isinstance(node, ast.Call):
            name = call_name(node)
            if name and name != "print":
                features.add(f"call:{name}")
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            features.add("for")
        elif isinstance(node, ast.While):
            features.add("while")
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            features.add("comprehension")
        elif isinstance(node, ast.FunctionDef):
            features.add("def")
            calls = {_call_name(n) for n in ast.walk(node) if isinstance(n, ast.Call)}
            if node.name in calls:
                features.add("recursion")
        elif isinstance(node, ast.Lambda):
            features.add("lambda")
    return features


def _referenced_nodes(tree: ast.Module) -> list[ast.AST]:
    """Узлы модуля и верхнеуровневых функций, на которые из них есть ссылки."""
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    pending = [
        node for node in tree.body if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    nodes = []
    while pending:
        for node in ast.walk(pending.pop()):
            nodes.append(node)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                function = functions.pop(node.id, None)
                if function is not None:
                    pending.append(function)
    return nodes


_OPERATORS = (ast.BinOp, ast.UnaryOp, ast.AugAssign, ast.BoolOp)
_RATIONAL_CONSTRUCTORS = {"fractions.Fraction", "sympy.Rational"}


def structured_signature(code: str) -> set[str] | None:
    """Сигнатура с операторами, их вложенностью и нормализацией вызовов.

    Свободные имена локальных функций не добавляют признаки. Невостребованные
    верхнеуровневые функции пропускаются по статическим ссылкам из модуля.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    nodes = _referenced_nodes(tree)
    local_functions = {
        node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    imports = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                imports[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def normalized_call(node: ast.Call) -> str | None:
        func = node.func
        name = _call_name(node)
        if isinstance(func, ast.Name):
            if func.id in local_functions:
                return None
            path = imports.get(func.id, func.id)
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            path = f"{imports.get(func.value.id, func.value.id)}.{func.attr}"
        else:
            return name
        if path in _RATIONAL_CONSTRUCTORS:
            return "rational"
        return path.rsplit(".", 1)[-1]

    features = _signature_features(nodes, normalized_call)
    for node in nodes:
        if isinstance(node, _OPERATORS):
            operator = type(node.op).__name__
            features.add(f"op:{operator}")
            for child in ast.iter_child_nodes(node):
                if isinstance(child, _OPERATORS):
                    features.add(f"op-pair:{operator}:{type(child.op).__name__}")
        elif isinstance(node, ast.Compare):
            features.update(f"cmp:{type(op).__name__}" for op in node.ops)
        elif isinstance(node, (ast.If, ast.IfExp, ast.Subscript)):
            features.add(type(node).__name__)
    return features


@lru_cache(maxsize=4096)
def _cached_signature(code: str, structured: bool) -> frozenset[str] | None:
    extract = structured_signature if structured else signature
    features = extract(code)
    return None if features is None else frozenset(features)


def signature_diversity(codes: Sequence[str], *, structured: bool = False) -> float:
    """Среднее по парам 1 − Jaccard сигнатур программ; nan, если разобранных меньше двух."""
    sets = [s for s in (_cached_signature(code, structured) for code in codes) if s is not None]
    if len(sets) < 2:
        return float("nan")
    distances = []
    for a, b in combinations(sets, 2):
        union = a | b
        distances.append(1.0 - len(a & b) / len(union) if union else 0.0)
    return float(np.mean(distances))
