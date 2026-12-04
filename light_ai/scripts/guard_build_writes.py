#!/usr/bin/env python3
"""Claude Code PreToolUse hook: keep light_ai/build/ disposable (CLAUDE.md, "Where things are").

build/ must survive `rm -rf build` at any moment: it holds only what a build, a test, tidy or a re-run
regenerates. The hook denies
  - Write / Edit / NotebookEdit of any file under build/ (logs and outputs come from redirected commands);
  - a Bash command that writes a document, settings, script, diff or JSON note into build/ (best effort: it reads
    the command text, not what a called script or interpreter writes; heredoc bodies are skipped, while a quoted
    `-> build/x.md` in a one-line argument still reads as a redirect: put such text in a heredoc or a file)
    (`>`, `>>`, `tee`, `cp`, `mv`, `install`, `ln`, `rsync`, `-o`, `--output`; `rsync` by its last argument only).
    Leading `sudo` / `env` with the flags listed in SUDO_FLAGS / ENV_FLAGS and `NAME=value` prefixes are skipped;
    other wrappers (`timeout`, `nice`, ...) and clustered or long wrapper flags hide the command from the check.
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
         'PR bodies, diffs, notes, scratch -> the session $TMPDIR scratchpad; agent state -> artifacts/agent_state/.')

KEPT_KINDS = ('.md', '.markdown', '.html', '.htm', '.ini', '.cfg', '.conf', '.yaml', '.yml', '.toml', '.json', '.diff',
              '.patch', '.py', '.sh', '.ps1', '.bak')
COPY_TOOLS = ('cp', 'mv', 'install', 'ln', 'rsync')
SPLIT_RE = re.compile(r'(&&|\|\||[;|\n&()])')
ARITH_RE = re.compile(r'\$\(\([^()]*\)\)')
HEREDOC_RE = re.compile(r'(?<!<)<<(?!<)-?\s*([\'"]?)([A-Za-z_]\w*)\1[^\n]*\n.*?(?:\n\s*\2\s*(?:\n|$)|\Z)', re.S)
NO_OUTPUT_O = ('grep', 'egrep', 'fgrep', 'rg', 'git')  # their -o is not an output file
ASSIGN_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*=')
SUDO_FLAGS = (('-n', '-E', '-H', '-i', '-k', '-s'), ('-u', '-g', '-C', '-D', '-h', '-p', '-r', '-t', '-T', '-U'))
ENV_FLAGS = (('-i', '-0'), ('-u', '-C', '-S'))
# -t / --target-directory DIR (rsync's -t keeps times) -> the short flags that take an argument (`-S.bak`, `-gstaff`)
TARGET_DIR_TOOLS = {'cp': 'S', 'mv': 'S', 'ln': 'S', 'install': 'Sgom'}


def unquote(word):
    return word.strip('\'"')


def split_words(simple):
    try:
        return shlex.split(simple, comments=True)
    except ValueError:
        return simple.split()


def strip_flags(words, flags):
    """Drops a wrapper (words[0]) and its leading flags: (one-token flags, flags with an argument); `--` ends them."""
    del words[0]
    while words and (words[0] in flags[0] or words[0] in flags[1]):
        del words[:2 if words[0] in flags[1] else 1]
    if words and words[0] == '--':
        del words[0]


def strip_wrappers(words):
    """The command behind leading `sudo [flags]`, `env [flags]` and `NAME=value` prefixes, in any order."""
    words = list(words)
    while words and (words[0] in ('sudo', 'env') or ASSIGN_RE.match(words[0])):
        if words[0] == 'sudo':
            strip_flags(words, SUDO_FLAGS)
            continue
        if words[0] == 'env':
            strip_flags(words, ENV_FLAGS)
            continue
        del words[0]
    return words


def cluster_dir(word, arg_flags):
    """The text after t in a short-flag cluster ('' = DIR is the next word), or None: no t, or a flag with an argument
    comes first (the rest of the word is that argument)."""
    for k, flag in enumerate(word[1:], 1):
        if flag == 't':
            return word[k + 1:]
        if flag in arg_flags:
            return None
    return None


def copy_target_dir(words):
    """(DIR, index of a separate DIR word or -1) of `-t DIR`, `-tDIR`, `--target-directory[=]DIR` and of a short-flag
    cluster ending in t (`-rt DIR`) or with DIR after t (`-rtDIR`), or (None, -1)."""
    for i, word in enumerate(words[1:], 1):
        if word == '--':  # operands only from here
            break
        if word == '--target-directory' and i + 1 < len(words):
            return words[i + 1], i + 1
        if word.startswith('--target-directory='):
            return word.split('=', 1)[1], -1
        tail = cluster_dir(word, TARGET_DIR_TOOLS[words[0]]) if word.startswith('-') and not word.startswith('--') else None
        if tail:
            return tail, -1
        if tail == '' and i + 1 < len(words):
            return words[i + 1], i + 1
    return None, -1


def write_targets(simple):
    """(target, sources, force_dir) triples a simple shell command writes to: redirections, tee, -o/--output and
    the cp/mv/... destination; force_dir marks a -t / --target-directory destination (a directory even if missing)."""
    out = [(unquote(m.group(1)), (), False)
           for m in re.finditer(r'(?<![<])>>?\|?\s*("[^"]*"|\'[^\']*\'|[^\s<>]+)', simple)]
    words = strip_wrappers(split_words(re.sub(r'\d*>>?\s*[^\s<>]+', ' ', simple)))
    for i, word in enumerate(words):
        if ((word == '-o' and words[0] not in NO_OUTPUT_O) or word == '--output') and i + 1 < len(words):
            out.append((words[i + 1], (), False))
        if word.startswith('--output='):
            out.append((word.split('=', 1)[1], (), False))
    if words and words[0] == 'tee':
        out += [(w, (), False) for w in words[1:] if not w.startswith('-')]
    if words and words[0] in COPY_TOOLS:
        dest, dest_at = copy_target_dir(words) if words[0] in TARGET_DIR_TOOLS else (None, -1)
        args = [w for i, w in enumerate(words) if i > 0 and i != dest_at and not w.startswith('-')]
        if dest is not None:
            out.append((dest, tuple(args), True))
        elif len(args) >= 2:
            out.append((args[-1], tuple(args[:-1]), False))
    return out


def cd_target(simple):
    """The directory of a `cd DIR` / `pushd DIR` command (leading -L / -P / -- skipped), else None."""
    words = split_words(simple)
    if not words or words[0] not in ('cd', 'pushd'):
        return None
    rest = words[1:]
    while rest and rest[0] in ('-L', '-P'):
        del rest[0]
    if rest and rest[0] == '--':
        del rest[0]
    return rest[0] if len(rest) == 1 else None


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
            new_cwd = cd_target(simple)
            if new_cwd is not None:  # `cd build && ...` moves the following commands
                cwd = os.path.join(cwd, os.path.expanduser(new_cwd))
                continue
            for target, sources, force_dir in write_targets(simple):
                if not in_build(target, cwd):
                    continue
                into_dir = force_dir or target.endswith('/') or os.path.isdir(os.path.join(cwd, os.path.expanduser(target)))
                if kept_kind(target) or (into_dir and any(kept_kind(src) for src in sources)):
                    return deny(f'Bash writes a kept kind of file into build/ ({simple.strip()!r}). ' + HOMES)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:  # pylint: disable=broad-except -- a broken guard must never block a tool call
        sys.exit(0)
