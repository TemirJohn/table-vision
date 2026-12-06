"""QR-код для ссылки «открыть зал на телефоне». Без внешних библиотек.

Байтовый режим, коррекция M, версии 1–6 (до 106 байт — для адреса в локальной сети с ключом хватает).
Алгоритм — по стандарту ISO/IEC 18004 (как в эталонной реализации Nayuki).
"""
from __future__ import annotations

# версия -> (EC-кодовых слов на блок, [(блоков, данных в блоке), …]) для уровня M
_BLOCKS = {1: (10, [(1, 16)]), 2: (16, [(1, 28)]), 3: (26, [(1, 44)]),
           4: (18, [(2, 32)]), 5: (24, [(2, 43)]), 6: (16, [(4, 27)])}
_ALIGN = {1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34]}


def _mul(x: int, y: int) -> int:
    z = 0
    for i in reversed(range(8)):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z


def _rs_divisor(degree: int) -> list[int]:
    res, root = [0] * (degree - 1) + [1], 1
    for _ in range(degree):
        for j in range(degree):
            res[j] = _mul(res[j], root)
            if j + 1 < degree:
                res[j] ^= res[j + 1]
        root = _mul(root, 2)
    return res


def _rs_remainder(data: list[int], div: list[int]) -> list[int]:
    res = [0] * len(div)
    for b in data:
        f = b ^ res.pop(0)
        res.append(0)
        for i, c in enumerate(div):
            res[i] ^= _mul(c, f)
    return res


def _codewords(data: bytes) -> tuple[int, list[int]]:
    for ver, (ec, groups) in _BLOCKS.items():
        cap = sum(n * k for n, k in groups)
        if 4 + 8 + 8 * len(data) <= cap * 8:
            break
    else:
        raise ValueError("слишком длинный текст для QR-кода")
    bits = [0, 1, 0, 0] + [(len(data) >> i) & 1 for i in reversed(range(8))]
    for b in data:
        bits += [(b >> i) & 1 for i in reversed(range(8))]
    bits += [0] * min(4, cap * 8 - len(bits))
    bits += [0] * (-len(bits) % 8)
    words = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(words) < cap:
        words.append(pad)
        pad ^= 0xEC ^ 0x11
    blocks, pos, div = [], 0, _rs_divisor(ec)
    for n, k in groups:
        for _ in range(n):
            blocks.append((words[pos:pos + k], _rs_remainder(words[pos:pos + k], div)))
            pos += k
    out = []
    for i in range(max(len(d) for d, _ in blocks)):
        out += [d[i] for d, _ in blocks if i < len(d)]
    for i in range(ec):
        out += [e[i] for _, e in blocks]
    return ver, out


_MASKS = [lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
          lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
          lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
          lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0]


def _penalty(m: list[list[bool]]) -> int:
    n, score = len(m), 0
    lines = m + [list(c) for c in zip(*m)]
    for line in lines:
        run, prev = 0, None
        for v in line:
            run = run + 1 if v == prev else 1
            prev = v
            if run == 5:
                score += 3
            elif run > 5:
                score += 1
        s = "".join("1" if v else "0" for v in line)
        score += 40 * (s.count("10111010000") + s.count("00001011101"))
    for y in range(n - 1):
        for x in range(n - 1):
            if m[y][x] == m[y][x + 1] == m[y + 1][x] == m[y + 1][x + 1]:
                score += 3
    dark = sum(map(sum, m))
    score += 10 * (abs(dark * 20 - n * n * 10) // (n * n))
    return score


def matrix(text: str) -> list[list[bool]]:
    ver, cw = _codewords(text.encode("utf-8"))
    n = ver * 4 + 17
    mod = [[False] * n for _ in range(n)]
    fn = [[False] * n for _ in range(n)]

    def put(x, y, v):
        mod[y][x], fn[y][x] = v, True

    for i in range(n):                      # синхрополосы
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    for cx, cy in ((3, 3), (n - 4, 3), (3, n - 4)):  # поисковые узоры с разделителями
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                x, y = cx + dx, cy + dy
                if 0 <= x < n and 0 <= y < n:
                    d = max(abs(dx), abs(dy))
                    put(x, y, d not in (2, 4))
    al = _ALIGN[ver]
    for i, ax in enumerate(al):             # выравнивающие узоры
        for j, ay in enumerate(al):
            if (i, j) in ((0, 0), (0, len(al) - 1), (len(al) - 1, 0)):
                continue
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    put(ax + dx, ay + dy, max(abs(dx), abs(dy)) != 1)
    for i in range(9):                      # место под формат
        for x, y in ((8, i), (i, 8), (n - 1 - i, 8) if i < 8 else (8, 8), (8, n - 1 - i) if i < 8 else (8, 8)):
            if not fn[y][x]:
                put(x, y, False)

    i, right = 0, n - 1                     # данные змейкой снизу справа
    while right >= 1:
        if right == 6:
            right = 5
        for vert in range(n):
            for j in range(2):
                x = right - j
                y = n - 1 - vert if ((right + 1) & 2) == 0 else vert
                if not fn[y][x] and i < len(cw) * 8:
                    mod[y][x] = bool((cw[i >> 3] >> (7 - (i & 7))) & 1)
                    i += 1
        right -= 2

    best = None
    for k, mask in enumerate(_MASKS):
        m = [[mod[y][x] ^ (not fn[y][x] and mask(x, y)) for x in range(n)] for y in range(n)]
        data = k                            # уровень M = 00
        rem = data
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bits = (data << 10 | rem) ^ 0x5412
        b = [(bits >> j) & 1 == 1 for j in range(15)]
        for j in range(6):
            m[j][8] = b[j]
        m[7][8], m[8][8], m[8][7] = b[6], b[7], b[8]
        for j in range(9, 15):
            m[8][14 - j] = b[j]
        for j in range(8):
            m[8][n - 1 - j] = b[j]
        for j in range(8, 15):
            m[n - 15 + j][8] = b[j]
        m[n - 8][8] = True
        p = _penalty(m)
        if best is None or p < best[0]:
            best = (p, m)
    return best[1]


def svg(text: str, border: int = 4, color: str = "#16171c") -> str:
    m = matrix(text)
    n = len(m) + 2 * border
    path = "".join(f"M{x + border} {y + border}h1v1h-1z" for y, row in enumerate(m) for x, v in enumerate(row) if v)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" shape-rendering="crispEdges">'
            f'<rect width="{n}" height="{n}" fill="#fff"/><path d="{path}" fill="{color}"/></svg>')
