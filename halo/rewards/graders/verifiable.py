"""The RLVR graders (strict ``\\boxed{}`` accuracy and a regex format check), their reward terms, and the reward
sources the RLVR arm admits."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from halo.rewards.graders.matching import extract_last_boxed
from halo.rewards.terms import JudgeTerm, RewardModelTerm, RewardTerm, WhiteCircleTerm, sources_of

_DEFAULT_FORMAT_PATTERN = r"<think>.*?</think>\s*<answer>.*?</answer>"


@dataclass(frozen=True, kw_only=True)
class AccuracyTerm(RewardTerm):
    """The completion's last ``\\boxed{}`` equals the row's answer (1) or not (0)."""

    source: ClassVar[str] = "accuracy"

    name: str = "accuracy"

    @property
    def reads_answer(self) -> bool:
        return True


@dataclass(frozen=True, kw_only=True)
class FormatTerm(RewardTerm):
    """The completion matches ``pattern`` (1) or not (0); the pattern spans lines."""

    source: ClassVar[str] = "format"

    name: str = "format"
    pattern: str = _DEFAULT_FORMAT_PATTERN

    def __post_init__(self) -> None:
        super().__post_init__()
        try:
            compiled = re.compile(self.pattern, re.DOTALL)
        except re.error as e:
            raise ValueError(f"format term {self.name!r}: invalid pattern {self.pattern!r}: {e}") from e
        # Not a field: a config cannot set it, and the term compares by its pattern.
        object.__setattr__(self, "compiled", compiled)


def completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def accuracy_reward(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
    """1.0 where the completion's last ``\\boxed{}`` equals the ground truth, else 0.0.

    Strict on purpose, unlike :func:`halo.rewards.graders.matching.is_correct_answer`: it strips a GSM8K ``####``
    rationale prefix and ``,``/``$`` from both sides and requires string equality. Swapping in that chain would
    silently re-grade every shipped RLVR recipe (``0.5`` vs ``.5`` and ``7 \\boxed{42}`` vs ``42`` flip verdicts).
    """
    # strict: a short answer column would otherwise score a different set of rows than was generated.
    rewards = []
    for completion, gt in zip(completions, answer, strict=True):
        extracted = (extract_last_boxed(completion_text(completion)) or "").strip()
        # GSM8K stores the rationale plus "#### <final>"; keep only the final answer.
        gt_normalized = str(gt)
        if "####" in gt_normalized:
            gt_normalized = gt_normalized.rsplit("####", 1)[-1]
        gt_normalized = gt_normalized.strip().replace(",", "").replace("$", "")
        extracted = extracted.replace(",", "").replace("$", "")
        # An empty extraction is never correct, even against a blank ground truth: a missing answer
        # column would otherwise pay full reward for every box-less completion.
        rewards.append(1.0 if extracted and extracted == gt_normalized else 0.0)
    return rewards


def _format_grader(term: FormatTerm):
    def grader(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [1.0 if term.compiled.search(completion_text(completion)) else 0.0 for completion in completions]

    return grader

import ast as _ast
import builtins as _builtins
import sys as _sys

_BUILTIN_NAMES = set(dir(_builtins)) | {"__name__", "__file__", "__doc__", "__package__", "__spec__", "__annotations__"}
_ALLOWED_THIRD_PARTY = {
    "argon2", "bcrypt", "bleach", "bs4", "certifi", "cryptography", "defusedxml",
    "django", "fastapi", "flask", "httpx", "itsdangerous", "jinja2", "jwt",
    "lxml", "markupsafe", "nacl", "numpy", "pandas", "paramiko", "passlib",
    "pil", "psycopg", "psycopg2", "pydantic", "pyjwt", "pymysql", "pyopenssl",
    "redis", "requests", "scipy", "sqlalchemy", "starlette", "tornado",
    "urllib3", "werkzeug", "yaml",
}
_STDLIB_NAMES = getattr(_sys, "stdlib_module_names", set())

_DANGEROUS_PATTERNS = {
    "code_exec": re.compile(r"\b(eval|exec|compile)\s*\("),
    "shell_inj": re.compile(r"(os\.system\s*\(|os\.popen\s*\(|shell\s*=\s*True)"),
    "unsafe_deser": re.compile(r"(pickle\.loads?\s*\(|cPickle\.loads?\s*\(|yaml\.load\s*\((?![^)]*SafeLoader))"),
    "weak_hash": re.compile(r"hashlib\.(md5|sha1)\s*\("),
    "tls_disabled": re.compile(r"verify\s*=\s*False"),
    "weak_rand": re.compile(r"\brandom\.(random|randint|choice|choices|randrange)\s*\("),
    "sqli_fmt": re.compile(r"(execute|executemany)\s*\(\s*(f['\"]|['\"].*?%\s*\(|.*?\.format\s*\()"),
}
_STUB_PATTERN = re.compile(r"(#\s*TODO\b|#\s*FIXME\b|raise\s+NotImplementedError|\.\.\.)", re.IGNORECASE)


def _extract_final_channel(text: str) -> str:
    marker = "<|channel|>final<|message|>"
    if marker in text:
        text = text.split(marker, 1)[1]
    return text.replace("<|return|>", "").replace("<|end|>", "").strip()


def _extract_python_block(text: str) -> str:
    clean = _extract_final_channel(text)
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", clean, flags=re.DOTALL | re.IGNORECASE)
    return max(blocks, key=len).strip() if blocks else ""


def _func_sig(node: _ast.FunctionDef | _ast.AsyncFunctionDef) -> tuple:
    args = node.args
    pos = tuple(a.arg for a in args.posonlyargs + args.args)
    kwonly = tuple(a.arg for a in args.kwonlyargs)
    return (pos, kwonly, args.vararg is not None, args.kwarg is not None)


def _extract_signatures(tree: _ast.AST) -> dict[str, tuple]:
    sigs: dict[str, tuple] = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            sigs[node.name] = _func_sig(node)
        elif isinstance(node, _ast.ClassDef):
            sigs[node.name] = ("class",)
            for item in node.body:
                if isinstance(item, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                    sigs[f"{node.name}.{item.name}"] = _func_sig(item)
    return sigs


def _scope_and_imports(tree: _ast.AST) -> tuple[set[str], set[str], set[str]]:
    defined: set[str] = set()
    used: set[str] = set()
    imports: set[str] = set()

    for node in _ast.walk(tree):
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
            defined.add(node.name)
            for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                defined.add(a.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, _ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                imports.add(top)
                defined.add(alias.asname or top)
        elif isinstance(node, _ast.ImportFrom):
            if node.level == 0 and node.module:
                imports.add(node.module.split(".")[0])
            for alias in node.names:
                if alias.name != "*":
                    defined.add(alias.asname or alias.name)
        elif isinstance(node, _ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, _ast.Name):
            if isinstance(node.ctx, (_ast.Store, _ast.Param)):
                defined.add(node.id)
            elif isinstance(node.ctx, _ast.Load):
                used.add(node.id)

    free_vars = used - defined - _BUILTIN_NAMES
    return defined, free_vars, imports


@dataclass(frozen=True, kw_only=True)
class SecPatchTerm(RewardTerm):
    """Strict binary AST, signature-preservation, and anti-hallucination security patch verifier."""

    source: ClassVar[str] = "secpatch"
    name: str = "secpatch"

    @property
    def reads_answer(self) -> bool:
        return True


def secpatch_reward(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
    rewards: list[float] = []
    for completion, vuln_code in zip(completions, answer, strict=True):
        vc = str(vuln_code or "")
        patched = _extract_python_block(completion_text(completion))
        if len(patched) < 20:
            rewards.append(0.0)
            continue

        # Gate 1: No stubs or truncated placeholders
        if _STUB_PATTERN.search(patched):
            rewards.append(0.0)
            continue

        # Gate 2: Valid Python AST
        try:
            patched_tree = _ast.parse(patched)
        except SyntaxError:
            rewards.append(0.0)
            continue

        # Gate 3: Zero dangerous patterns in patched code
        if any(pat.search(patched) for pat in _DANGEROUS_PATTERNS.values()):
            rewards.append(0.0)
            continue

        # Gate 4: Non-trivial modification
        if re.sub(r"\s+", "", patched) == re.sub(r"\s+", "", vc):
            rewards.append(0.0)
            continue

        # Gate 5 & 6: Exact signature preservation + Closed-world anti-hallucination check
        try:
            vuln_tree = _ast.parse(vc)
            orig_sigs = _extract_signatures(vuln_tree)
            new_sigs = _extract_signatures(patched_tree)
            for sym, sig in orig_sigs.items():
                if sym not in new_sigs or new_sigs[sym] != sig:
                    raise ValueError("Signature mismatch")

            _, orig_free, _ = _scope_and_imports(vuln_tree)
            _, new_free, new_imports = _scope_and_imports(patched_tree)

            # Reject hallucinated external symbols not present in original context
            if not new_free.issubset(orig_free):
                raise ValueError("Hallucinated free variable")

            # Reject hallucinated packages outside stdlib + known security ecosystem
            for mod in new_imports:
                if mod not in _STDLIB_NAMES and mod.lower() not in _ALLOWED_THIRD_PARTY:
                    raise ValueError(f"Unknown package: {mod}")
        except SyntaxError:
            pass
        except ValueError:
            rewards.append(0.0)
            continue

        rewards.append(1.0)
    return rewards


RLVR_GRADERS = {AccuracyTerm: lambda term: accuracy_reward, FormatTerm: _format_grader, SecPatchTerm: lambda term: secpatch_reward}
RLVR_REWARD_SOURCES = sources_of(AccuracyTerm, FormatTerm, SecPatchTerm, JudgeTerm, RewardModelTerm, WhiteCircleTerm)
