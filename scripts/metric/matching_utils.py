from __future__ import annotations


def _hungarian_minimize(cost_matrix: list[list[float]]) -> list[int]:
    n = len(cost_matrix)
    if n == 0:
        return []

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0

            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost_matrix[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def optimal_row_matching(score_matrix: list[list[float]]) -> list[tuple[int, int, float]]:
    """
    Maximize total score for one-to-one row/col matching.
    Each row is matched to at most one column; unmatched rows are allowed (score=0).
    Returns matches as (row_idx, col_idx, score), excluding dummy matches.
    """
    n_rows = len(score_matrix)
    n_cols = len(score_matrix[0]) if n_rows > 0 else 0
    if n_rows == 0 or n_cols == 0:
        return []

    size = max(n_rows, n_cols)
    square_scores = [[0.0] * size for _ in range(size)]
    max_score = 0.0

    for i in range(n_rows):
        row = score_matrix[i]
        for j in range(n_cols):
            value = float(row[j])
            square_scores[i][j] = value
            if value > max_score:
                max_score = value

    cost = [
        [max_score - square_scores[i][j] for j in range(size)]
        for i in range(size)
    ]

    assignment = _hungarian_minimize(cost)
    matches: list[tuple[int, int, float]] = []
    for row_idx in range(n_rows):
        col_idx = assignment[row_idx]
        if 0 <= col_idx < n_cols:
            matches.append((row_idx, col_idx, square_scores[row_idx][col_idx]))
    return matches

