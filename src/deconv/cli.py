"""The `deconv` command line (also `python -m deconv`). One subcommand per task; each is a function
`_cmd_<name>(args) -> exit code` registered in `build_parser`.

Exit codes (shared by every subcommand): 0 done, 2 bad input, 3 method not applicable to this input, 4 the method
failed while running.
"""

import argparse
import json
import sys

EXIT_OK, EXIT_BAD_INPUT, EXIT_NOT_APPLICABLE, EXIT_METHOD_FAILED = 0, 2, 3, 4


def _needs(r):
    parts = [w for w, on in [('cells', r.cells), ('metacells', r.metacells)] if on]
    if r.min_reference_samples > 1:
        parts.append(f'>={r.min_reference_samples} ref samples')
    if r.min_bulk_samples > 1:
        parts.append(f'>={r.min_bulk_samples} bulk samples')
    parts += list(r.python_extras) + list(r.external)
    return ', '.join(parts) or '-'


def _cmd_methods(args, out=None):
    from deconv import methods
    out = out or sys.stdout
    if args.json:
        json.dump(methods.describe(), out, indent=2)
        out.write('\n')
        return EXIT_OK
    rows = [('method', 'class', 'needs', 'metacell weights', 'in catalog()')]
    for n in methods.names():
        s = methods.spec(n)
        rows.append((n, s.cls.__name__, _needs(s.requirements()), 'yes' if s.returns_metacell_weights else 'no',
                     'yes' if s.in_default_catalog else 'no'))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        out.write('  '.join(c.ljust(k) for c, k in zip(r, w)).rstrip() + '\n')
    out.write("\nDefault parameters, requirements and notes: deconv methods --json\n")
    return EXIT_OK


def build_parser():
    from deconv import __version__
    p = argparse.ArgumentParser(prog='deconv', description='Bulk deconvolution with a single-cell reference.')
    p.add_argument('--version', action='version', version=f'deconv {__version__}')
    sub = p.add_subparsers(dest='command', metavar='<command>', required=True)

    m = sub.add_parser('methods', help='list the methods and their requirements',
                       description='List the registered methods: what each needs (cells, metacells, minimum '
                                   'reference and bulk samples), whether it returns metacell weights, and its '
                                   'default parameters (with --json).')
    m.add_argument('--json', action='store_true', help='machine-readable output (format_version 1)')
    m.set_defaults(func=_cmd_methods)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
