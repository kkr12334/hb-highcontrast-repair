"""Check that the released files differ from the original working files only as declared.

For every released .py file with an original, two comparisons are made:
  1. ast.dump of both parse trees after removing docstrings (module, class and function level);
  2. the tokenize token stream after dropping COMMENT and NL tokens and the docstring tokens.
If both are identical the file differs from its original at most in comments and docstrings. Other files are compared
byte for byte. A file whose code (or, for other files, content) was changed on purpose must be listed in the declared
file with its reason; it is then reported as "changed (declared)". Any other difference is an error.

Usage:
  python check_equivalence.py --orig <original root> --clean <released root> --list <paths file>
                              [--declared <declared changes file>] --out EQUIVALENCE.txt

<original root> is a tree laid out like the released root that holds the original files; <paths file> names, one per
line, the relative paths to compare. Each line of <declared changes file> is "<relative path> | <reason>".
"""
import argparse, ast, hashlib, io, os, sys, tokenize


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _is_doc(stmt):
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and _is_doc(node.body[0]):
                node.body = node.body[1:]
    return tree


def docstring_spans(tree):
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and _is_doc(node.body[0]):
                s = node.body[0]
                spans.append((s.lineno, s.col_offset, s.end_lineno, s.end_col_offset))
    return spans


def token_stream(text):
    spans = set(docstring_spans(ast.parse(text)))
    out, skip_newline = [], False
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        if t.type in (tokenize.COMMENT, tokenize.NL):
            continue
        if t.type == tokenize.STRING and (t.start[0], t.start[1], t.end[0], t.end[1]) in spans:
            skip_newline = True
            continue
        if skip_newline:
            skip_newline = False
            if t.type == tokenize.NEWLINE:
                continue
        out.append((t.type, t.string))
    return out


def compare(orig_path, clean_path):
    a = open(orig_path, encoding='utf-8').read()
    b = open(clean_path, encoding='utf-8').read()
    ast_equal = ast.dump(strip_docstrings(ast.parse(a))) == ast.dump(strip_docstrings(ast.parse(b)))
    return ast_equal, token_stream(a) == token_stream(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig', required=True); ap.add_argument('--clean', required=True)
    ap.add_argument('--list', required=True); ap.add_argument('--declared'); ap.add_argument('--out', required=True)
    args = ap.parse_args()
    paths = [p.strip() for p in open(args.list, encoding='utf-8') if p.strip()]
    declared = {}
    if args.declared:
        for line in open(args.declared, encoding='utf-8'):
            if line.strip() and not line.startswith('#'):
                p, reason = (x.strip() for x in line.split('|', 1))
                declared[p] = reason
    lines = ['# Equivalence of the released files with the original working files',
             '# columns: status | original SHA-256 | released SHA-256 | path',
             '# "byte-identical": copied unchanged',
             '# "AST-equal (docstrings removed)": also token-stream-equal (comments, NL and docstring tokens dropped),',
             '#   i.e. the file differs from the original at most in comments and docstrings',
             '# "changed (declared)": a deliberate change, with its reason; see RELEASE_NOTES.md']
    counts = dict(identical=0, ast_equal=0, declared=0, undeclared=0)
    for rel in sorted(paths):
        op, cp = os.path.join(args.orig, rel), os.path.join(args.clean, rel)
        so, sc = sha256(op), sha256(cp)
        if so == sc:
            status = 'byte-identical'; counts['identical'] += 1
        elif rel.endswith('.py') and all(compare(op, cp)):
            status = 'AST-equal (docstrings removed)'; counts['ast_equal'] += 1
        elif rel in declared:
            status = 'changed (declared): ' + declared[rel]; counts['declared'] += 1
        else:
            status = 'DIFFERENT (undeclared)'; counts['undeclared'] += 1
        lines.append(f'{status} | {so} | {sc} | {rel}')
    unused = sorted(set(declared) - set(paths))
    lines.append('# %d files: %d byte-identical, %d AST-equal, %d changed as declared, %d undeclared differences'
                 % (len(paths), counts['identical'], counts['ast_equal'], counts['declared'], counts['undeclared']))
    if unused:
        lines.append('# declared but not compared: ' + ', '.join(unused))
    with open(args.out, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(l for l in lines if l.startswith(('DIFFERENT', 'changed', '# ')) and not l.startswith('# "')))
    return 1 if counts['undeclared'] else 0


if __name__ == '__main__':
    sys.exit(main())
