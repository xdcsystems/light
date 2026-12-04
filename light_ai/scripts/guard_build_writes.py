#!/usr/bin/env python3
"""Claude Code PreToolUse hook: keep light_ai/build/ disposable (CLAUDE.md, "Where things are").

build/ must survive `rm -rf build` at any moment: it holds only what a build, a test, tidy or a re-run
regenerates. The hook denies
  - Write / Edit / NotebookEdit of any file under build/ (logs and outputs come from redirected commands);
  - a Bash command that writes a document, settings, script, diff or JSON note into build/ (best effort: it reads
    the command text, not what a called script or interpreter writes; heredoc bodies are skipped, while a quoted
    `-> build/x.md` in a one-line argument still reads as a redirect: put such text in a heredoc or a file)
    (`>`, `>>`, `tee`, `cp`, `mv`, `install`, `ln`, `rsync`, `-o`, `--output`).
Input: the hook JSON on stdin. Output: a deny decision on stdout, or nothing (exit 0) to let the call run.
"""
import json
import os
import re
import shlex
import sys

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
BUILD = os.path.realpath(os.path.join(ROOT, 'build'))  # build/ may itself be a symlink (#48)

HOMES = ('build/ is disposable (rm -rf build must cost only a rebuild/re-run). Put it where it belongs: '
         'INI/settings -> config/; recordings, captured frames, datasets -> dataset_*/; models -> misc/ or '
         'artifacts/archive_models/; baselines to keep -> artifacts/baselines/; ad-hoc scripts -> artifacts/scripts/ '
         '(reusable ones -> scripts/ or tools/ by PR); reports, audits, task specs -> Google Drive gdrive:light_ai_docs/; '
         'PR bodies, diffs, notes, scratch -> the session $TMPDIR scratchpad.')

KEPT_KINDS = ('.md', '.markdown', '.html', '.htm', '.ini', '.cfg', '.conf', '.yaml', '.yml', '.toml', '.json', '.diff',
              '.patch', '.py', '.sh', '.ps1', '.bak')
COPY_TOOLS = ('cp', 'mv', 'install', 'ln', 'rsync')
SPLIT_RE = re.compile(r'(&&|\|\||[;|\n&()])')
ARITH_RE = re.compile(r'\$\(\([^()]*\)\)')
HEREDOC_RE = re.compile(r'(?<!<)<<(?!<)-?\s*([\'"]?)([A-Za-z_]\w*)\1[^\n]*\n.*?(?:\n\s*\2\s*(?:\n|$)|\Z)', re.S)
NO_OUTPUT_O = ('grep', 'egrep', 'fgrep', 'rg', 'git')  # their -o is not an output file


def unquote(word):
    return word.strip('\'"')


def write_targets(simple):
    """(target, sources) pairs a simple shell command writes to: redirections, tee, -o/--output, cp/mv/... dest."""
    out = [(unquote(m.group(1)), ()) for m in re.finditer(r'(?<![<])>>?\|?\s*("[^"]*"|\'[^\']*\'|[^\s<>]+)', simple)]
    try:
        words = shlex.split(re.sub(r'\d*>>?\s*[^\s<>]+', ' ', simple), comments=True)
    except ValueError:
        words = simple.split()
    words = [w for w in words if w not in ('sudo', '-n', 'env')]
    for i, word in enumerate(words):
        if word in ('-o', '--output') and i + 1 < len(words) and words[0] not in NO_OUTPUT_O:
            out.append((words[i + 1], ()))
        if word.startswith('--output='):
            out.append((word.split('=', 1)[1], ()))
    if words and words[0] == 'tee':
        out += [(w, ()) for w in words[1:] if not w.startswith('-')]
    if words and words[0] in COPY_TOOLS:
        args = [w for w in words[1:] if not w.startswith('-')]
        if '-t' in words and words.index('-t') + 1 < len(words):
            dest = words[words.index('-t') + 1]
            out.append((dest, tuple(a for a in args if a != dest)))
        elif len(args) >= 2:
            out.append((args[-1], tuple(args[:-1])))
    return out


def kept_kind(path):
    return path.lower().endswith(KEPT_KINDS)


def deny(reason):
    json.dump({'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny',
                                      'permissionDecisionReason': reason}}, sys.stdout)
    return 0


def in_build(path, cwd):
    full = os.path.realpath(os.path.join(cwd, os.path.expanduser(path)))
    return full == BUILD or full.startswith(BUILD + os.sep)


def main():
    try:
        event = json.load(sys.stdin)
    except ValueError:
        return 0
    tool = event.get('tool_name', '')
    args = event.get('tool_input') or {}
    cwd = event.get('cwd') or os.getcwd()
    if tool in ('Write', 'Edit', 'NotebookEdit'):
        path = args.get('file_path') or args.get('notebook_path') or ''
        if path and in_build(path, cwd):
            return deny(f'{tool} into {path} is forbidden. ' + HOMES)
        return 0
    if tool == 'Bash':
        cmd = args.get('command') or ''
        if 'build' not in cmd and not in_build('.', cwd):
            return 0
        # A heredoc body is data (a commit message, a script), not commands: keep only its first line.
        cmd = HEREDOC_RE.sub(lambda m: m.group(0).split('\n', 1)[0] + '\n', ARITH_RE.sub(' ', cmd))
        saved = []  # cwd before each `(`: a subshell's `cd` ends at its `)`
        for simple in SPLIT_RE.split(cmd):
            if simple == '(':
                saved.append(cwd)
            if simple == ')' and saved:
                cwd = saved.pop()
            words = simple.split()
            if len(words) == 2 and words[0] in ('cd', 'pushd'):  # `cd build && ...` moves the following commands
                cwd = os.path.join(cwd, os.path.expanduser(unquote(words[1])))
                continue
            for target, sources in write_targets(simple):
                if not in_build(target, cwd):
                    continue
                into_dir = target.endswith('/') or os.path.isdir(os.path.join(cwd, target))
                if kept_kind(target) or (into_dir and any(kept_kind(src) for src in sources)):
                    return deny(f'Bash writes a kept kind of file into build/ ({simple.strip()!r}). ' + HOMES)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:  # pylint: disable=broad-except -- a broken guard must never block a tool call
        sys.exit(0)
