import re

def evaluate(operations):
    # operations: list of ["set", cell, value] or ["get", cell]
    # return a list with one result per "get"
    cells = {}
    results = []

    def eval_expr(expr, visiting):
        # Tokenize into cell references, integer literals, and operators (+, -, *)
        tokens = re.findall(r'[A-Z]+\d+|\d+|[+\-*]', expr)
        if not tokens:
            return 0

        # Resolve all operands (cells or integers) first
        resolved = []
        for token in tokens:
            if token in ('+', '-', '*'):
                resolved.append(token)
            elif token.isdigit():
                resolved.append(int(token))
            else:
                val = get_cell(token, visiting)
                if val == "CYCLE":
                    return "CYCLE"
                resolved.append(val)

        # Pass 1: Handle multiplication (*) for operator precedence
        after_mul = [resolved[0]]
        i = 1
        while i < len(resolved):
            op = resolved[i]
            num = resolved[i + 1]
            if op == '*':
                after_mul[-1] *= num
            else:
                after_mul.append(op)
                after_mul.append(num)
            i += 2

        # Pass 2: Handle addition (+) and subtraction (-) left-to-right
        total = after_mul[0]
        i = 1
        while i < len(after_mul):
            op = after_mul[i]
            num = after_mul[i + 1]
            if op == '+':
                total += num
            elif op == '-':
                total -= num
            i += 2

        return total

    def get_cell(cell, visiting):
        if cell in visiting:
            return "CYCLE"
        if cell not in cells:
            return 0

        raw = cells[cell]
        if not raw.startswith('='):
            return int(raw)

        visiting.add(cell)
        val = eval_expr(raw[1:], visiting)
        visiting.remove(cell)
        return val

    for op in operations:
        if op[0] == "set":
            cells[op[1]] = op[2]
        elif op[0] == "get":
            results.append(get_cell(op[1], set()))

    return results