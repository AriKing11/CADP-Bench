import argparse
import json
import re
from dataclasses import dataclass, field


TEXT_WEIGHT = 0.5
STRUCT_WEIGHT = 0.5

ALGO_ENV_RE = re.compile(
    r"\\begin\{algorithmic\*?\}(?P<body>[\s\S]*?)\\end\{algorithmic\*?\}",
    re.IGNORECASE,
)
ALGORITHM_ENV_RE = re.compile(
    r"\\begin\{algorithm\*?\}(?P<body>[\s\S]*?)\\end\{algorithm\*?\}",
    re.IGNORECASE,
)
BEGIN_END_ENV_LINE_RE = re.compile(
    r"^\s*\\(begin|end)\{[^{}]+\}\s*$",
    re.IGNORECASE,
)
LINE_BREAK_RE = re.compile(r"\\\\(?:\[[^\]]*\])?\*?")
INLINE_CMD_BREAK_RE = re.compile(
    r"(?<!\n)(\\(?:Statex?|STATE|ForAll|For|While|If|ElseIf|ElsIf|Else|"
    r"Repeat|Until|Loop|Return|Require|Ensure|Input|Output|EndFor|EndForAll|"
    r"EndWhile|EndIf|EndRepeat|EndLoop|EndFunction|EndProcedure|KwIn|KwOut|"
    r"KwData|KwResult|KwRet)\b)",
    re.IGNORECASE,
)

# Commands that are not algorithm steps.
IGNORE_LINE_COMMANDS = {
    "caption",
    "label",
}

# Map command names to normalized structural labels.
BLOCK_OPEN_MAP = {
    "for": "FOR",
    "forall": "FOR",
    "while": "WHILE",
    "if": "IF",
    "repeat": "REPEAT",
    "loop": "LOOP",
    "function": "FUNCTION",
    "procedure": "PROCEDURE",
}

ELSE_MAP = {
    "else": "ELSE",
    "elseif": "ELSEIF",
    "elsif": "ELSEIF",
}

BLOCK_CLOSE_MAP = {
    "endfor": "FOR",
    "endforall": "FOR",
    "endwhile": "WHILE",
    "endif": "IF",
    "endrepeat": "REPEAT",
    "endloop": "LOOP",
    "endfunction": "FUNCTION",
    "endprocedure": "PROCEDURE",
}

RETURN_COMMANDS = {
    "return",
    "kwret",
}

STEP_COMMANDS = {
    "state",
    "statex",
    "require",
    "ensure",
    "input",
    "output",
    "kwin",
    "kwout",
    "kwdata",
    "kwresult",
}

TEXT_PREFIX_MAP = {
    "for": "for",
    "forall": "for",
    "while": "while",
    "if": "if",
    "else": "else",
    "elseif": "elseif",
    "elsif": "elseif",
    "repeat": "repeat",
    "until": "until",
    "return": "return",
    "require": "require",
    "ensure": "ensure",
    "input": "input",
    "output": "output",
}

# Strip only these trailing punctuations by spec.
TRAILING_PUNC_RE = re.compile(r"[;；\.。]+$")


@dataclass
class TreeNode:
    label: str
    children: list = field(default_factory=list)


def strip_latex_comment(line: str) -> str:
    out = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "%" and (i == 0 or line[i - 1] != "\\"):
            break
        out.append(ch)
        i += 1
    return "".join(out)


def extract_algorithm_body(text: str) -> str:
    source = str(text or "")
    blocks = [m.group("body") for m in ALGO_ENV_RE.finditer(source)]
    if blocks:
        return "\n".join(blocks)

    blocks = [m.group("body") for m in ALGORITHM_ENV_RE.finditer(source)]
    if blocks:
        return "\n".join(blocks)

    return source


def split_algorithm_lines(text: str) -> list:
    body = extract_algorithm_body(text)
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    body = LINE_BREAK_RE.sub("\n", body)
    body = INLINE_CMD_BREAK_RE.sub(r"\n\1", body)
    out = []
    for raw in body.split("\n"):
        line = strip_latex_comment(raw).strip()
        if line:
            out.append(line)
    return out


def detect_leading_command(line: str):
    m = re.match(r"^\s*\\([A-Za-z@]+)\*?\b", line)
    if not m:
        return None
    return m.group(1).lower()


def normalize_text_step(line: str) -> str:
    text = line.strip()
    cmd = detect_leading_command(text)
    prefix = ""

    if cmd:
        if cmd in IGNORE_LINE_COMMANDS:
            return ""
        if cmd in TEXT_PREFIX_MAP:
            prefix = TEXT_PREFIX_MAP[cmd] + " "
        # Remove one leading command token.
        text = re.sub(r"^\s*\\[A-Za-z@]+\*?\b", " ", text, count=1)

    # Keep command names as plain tokens where possible, then flatten symbols.
    text = text.replace("~", " ")
    text = text.replace("$", " ")
    text = re.sub(r"\\([A-Za-z@]+)\*?", r" \1 ", text)
    text = text.replace("{", " ").replace("}", " ")
    text = text.replace("[", " ").replace("]", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = TRAILING_PUNC_RE.sub("", text).strip()
    text = (prefix + text).strip().lower()
    return text


def extract_text_steps(text: str) -> list:
    steps = []
    for line in split_algorithm_lines(text):
        if BEGIN_END_ENV_LINE_RE.match(line):
            continue
        step = normalize_text_step(line)
        if step:
            steps.append(step)
    return steps


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            replace = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, delete, replace))
        prev = cur
    return prev[-1]


def normalized_edit_similarity(gt: str, pred: str) -> float:
    g = gt or ""
    p = pred or ""
    upper = max(len(g), len(p))
    if upper == 0:
        return 1.0
    dist = levenshtein_distance(g, p)
    score = 1.0 - (dist / upper)
    return max(0.0, min(1.0, score))


def text_reproduction_score(gt_steps: list, pred_steps: list) -> float:
    n = len(gt_steps)
    if n == 0:
        return 1.0 if len(pred_steps) == 0 else 0.0

    total = 0.0
    for idx, gt_step in enumerate(gt_steps):
        pred_step = pred_steps[idx] if idx < len(pred_steps) else ""
        total += normalized_edit_similarity(gt_step, pred_step)
    return total / n


def close_if_block(stack: list) -> None:
    while len(stack) > 1 and stack[-1].label not in {"IF", "ELSE", "ELSEIF"}:
        stack.pop()
    if len(stack) > 1 and stack[-1].label in {"ELSE", "ELSEIF"}:
        stack.pop()
    if len(stack) > 1 and stack[-1].label in {"IF", "ELSEIF"}:
        stack.pop()


def close_block(stack: list, target: str) -> None:
    while len(stack) > 1 and stack[-1].label != target:
        stack.pop()
    if len(stack) > 1 and stack[-1].label == target:
        stack.pop()


def build_structure_tree(text: str) -> TreeNode:
    root = TreeNode("ALGORITHM")
    stack = [root]

    for line in split_algorithm_lines(text):
        if BEGIN_END_ENV_LINE_RE.match(line):
            continue

        cmd = detect_leading_command(line)
        if cmd in IGNORE_LINE_COMMANDS:
            continue

        if cmd in BLOCK_OPEN_MAP:
            node = TreeNode(BLOCK_OPEN_MAP[cmd])
            stack[-1].children.append(node)
            stack.append(node)
            continue

        if cmd in ELSE_MAP:
            label = ELSE_MAP[cmd]
            while len(stack) > 1 and stack[-1].label not in {"IF", "ELSE", "ELSEIF"}:
                stack.pop()
            if len(stack) > 1 and stack[-1].label in {"ELSE", "ELSEIF"}:
                stack.pop()

            if len(stack) > 1 and stack[-1].label in {"IF", "ELSEIF"}:
                parent_if = stack[-1]
                node = TreeNode(label)
                parent_if.children.append(node)
                stack.append(node)
            else:
                stack[-1].children.append(TreeNode("STEP"))
            continue

        if cmd in BLOCK_CLOSE_MAP:
            target = BLOCK_CLOSE_MAP[cmd]
            if target == "IF":
                close_if_block(stack)
            else:
                close_block(stack, target)
            continue

        if cmd in RETURN_COMMANDS:
            stack[-1].children.append(TreeNode("RETURN"))
            continue

        if cmd == "until":
            stack[-1].children.append(TreeNode("UNTIL"))
            close_block(stack, "REPEAT")
            continue

        if cmd in STEP_COMMANDS or cmd is None:
            stack[-1].children.append(TreeNode("STEP"))
            continue

        # Unknown commands are treated as generic steps.
        stack[-1].children.append(TreeNode("STEP"))

    return root


def tree_size(node: TreeNode, memo: dict) -> int:
    node_key = id(node)
    if node_key in memo:
        return memo[node_key]
    total = 1
    for child in node.children:
        total += tree_size(child, memo)
    memo[node_key] = total
    return total


def tree_edit_distance(a: TreeNode, b: TreeNode, memo: dict, size_memo: dict) -> int:
    key = (id(a), id(b))
    if key in memo:
        return memo[key]

    replace_cost = 0 if a.label == b.label else 1
    m = len(a.children)
    n = len(b.children)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] + tree_size(a.children[i - 1], size_memo)
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] + tree_size(b.children[j - 1], size_memo)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            del_cost = dp[i - 1][j] + tree_size(a.children[i - 1], size_memo)
            ins_cost = dp[i][j - 1] + tree_size(b.children[j - 1], size_memo)
            sub_cost = dp[i - 1][j - 1] + tree_edit_distance(
                a.children[i - 1], b.children[j - 1], memo, size_memo
            )
            dp[i][j] = min(del_cost, ins_cost, sub_cost)

    dist = replace_cost + dp[m][n]
    memo[key] = dist
    return dist


def structure_reproduction_score(gt_tree: TreeNode, pred_tree: TreeNode) -> float:
    size_memo = {}
    gt_size = tree_size(gt_tree, size_memo)
    pred_size = tree_size(pred_tree, size_memo)
    upper = max(gt_size, pred_size)
    if upper == 0:
        return 1.0

    ted = tree_edit_distance(gt_tree, pred_tree, memo={}, size_memo=size_memo)
    score = 1.0 - (ted / upper)
    return max(0.0, min(1.0, score))


def score_algorithm_pair(
    gt_algorithm: str,
    pred_algorithm: str,
    text_weight: float = TEXT_WEIGHT,
    struct_weight: float = STRUCT_WEIGHT,
) -> dict:
    gt_steps = extract_text_steps(gt_algorithm)
    pred_steps = extract_text_steps(pred_algorithm)
    text_score = text_reproduction_score(gt_steps, pred_steps)

    gt_tree = build_structure_tree(gt_algorithm)
    pred_tree = build_structure_tree(pred_algorithm)
    struct_score = structure_reproduction_score(gt_tree, pred_tree)

    total_weight = text_weight + struct_weight
    if total_weight <= 0:
        final_score = 0.0
    else:
        final_score = (text_weight * text_score + struct_weight * struct_score) / total_weight

    return {
        "R_text": round(text_score, 6),
        "R_struct": round(struct_score, 6),
        "PRS": round(final_score, 6),
        "gt_step_count": len(gt_steps),
        "pred_step_count": len(pred_steps),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LaTeX pseudocode reproduction with text + structure metrics."
    )
    parser.add_argument("--gt", default="", help="Ground-truth algorithm string.")
    parser.add_argument("--pred", default="", help="Predicted algorithm string.")
    parser.add_argument("--gt-file", default="", help="Path to a file containing GT algorithm.")
    parser.add_argument("--pred-file", default="", help="Path to a file containing predicted algorithm.")
    parser.add_argument("--text-weight", type=float, default=TEXT_WEIGHT)
    parser.add_argument("--struct-weight", type=float, default=STRUCT_WEIGHT)
    args = parser.parse_args()

    gt = args.gt
    pred = args.pred
    if args.gt_file:
        with open(args.gt_file, "r", encoding="utf-8") as handle:
            gt = handle.read()
    if args.pred_file:
        with open(args.pred_file, "r", encoding="utf-8") as handle:
            pred = handle.read()

    result = score_algorithm_pair(
        gt_algorithm=gt,
        pred_algorithm=pred,
        text_weight=args.text_weight,
        struct_weight=args.struct_weight,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
