#!/bin/bash
# rules_lint.sh: the project rules that clang-tidy cannot see (AST matchers have no #include), part of the tidy
# gate (scripts/tidy_run.sh runs it after its self-test; #93). Stdlib python, the whole tree, well under 1 s.
# Usage: bash scripts/rules_lint.sh [root]   (default: the project root; the self-test passes tests/tidy_probe/lint)
# Scans first-party C++ sources/headers under src/, include/, tests/, modules/{telemetry,curiosity,seed_evolve,guard}/,
# modules/**/*.hpp (except modules/piper_worker/), and externals/biocore/{include,src}/, skipping tests/tidy_probe/,
# externals/biocore/third_party/, externals/inih/, externals/opencl_headers/, and kernels/.
# Also enforces:
#   no-cyrillic        directive U7: zero U+0400..U+04FF in any tracked text file (git ls-files -z)
#   no-evolution-leak  forbids references to third_party/bioneuroncore/evolution/ or orchestrator_evolution outside modules/seed_evolve/
#   polling-sleep      every sleep / yield call in src/, include/, the first-party modules and externals/biocore/ (not in
#                      tests/, tools/): threads block on an event; the allowed sleeps are in the allowlist
#   bare-thread        std::thread, std::jthread, std::async, pthread_create there: use JoiningThread or StackThread
#   child-process      fork, exec*, posix_spawn, popen, system there: services are long-lived, nothing is spawned
#   piper-isolation    forbids #include from light_ai include/ inside modules/piper_worker/ except "core/piper_framing.hpp"
# Allowlist: <root>/scripts/rules_allow.txt, one line per allowed finding: "<path> <rule> [<detail>]".
# Exit 0 clean, 1 findings, 2 usage.
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd -P)"
ROOT=${1:-"$HERE/.."}
if [ ! -d "$ROOT" ]; then
  echo "rules-lint: no such root: $ROOT"
  exit 2
fi
ROOT="$(cd "$ROOT" && pwd -P)"
exec python3 -I - "$ROOT" "$HERE/tidy_rules.yaml" <<'PYEOF'
import os, re, subprocess, sys

root = sys.argv[1]
if not os.path.exists(sys.argv[2]):
    print("rules-lint: no such config: " + sys.argv[2] + " (the custom check names come from it)")
    sys.exit(2)
with open(sys.argv[2], encoding="utf-8") as f:
    CFG = f.read()
CUSTOM = ["custom-" + m for m in re.findall(r'^\s*-\s*Name:\s*(\S+)', CFG, re.M)]
if not CUSTOM:
    print("rules-lint: FAIL -- no custom check names in " + sys.argv[2])
    sys.exit(1)
BUILTIN = ("misc-const-correctness",)
CHECKS = re.search(r"^Checks:\s*'([^']*)'", CFG, re.M)
ENTRIES = [c.strip() for c in CHECKS.group(1).split(",")] if CHECKS else []
for name in BUILTIN:
    last = [c for c in ENTRIES if c.lstrip("-") == name][-1:]
    if last != [name]:
        print("rules-lint: FAIL -- " + name + " is policed here but not enabled in the Checks of " + sys.argv[2])
        sys.exit(1)
POLICED = CUSTOM + list(BUILTIN)
MAX_COLS = 140
STD = set("""algorithm any array atomic bitset cassert cctype cerrno cfenv cfloat charconv chrono cinttypes climits
clocale cmath codecvt complex condition_variable csetjmp csignal cstdarg cstddef cstdint cstdio cstdlib cstring
ctime cuchar cwchar cwctype deque exception execution filesystem forward_list fstream functional future
initializer_list iomanip ios iosfwd iostream istream iterator limits list locale map memory memory_resource mutex
new numeric optional ostream queue random ratio regex scoped_allocator set shared_mutex sstream stack stdexcept
streambuf string string_view system_error thread tuple type_traits typeindex typeinfo unordered_map unordered_set
utility valarray variant vector""".split())
INC = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]')
NOLINT = re.compile(r'NOLINT(NEXTLINE|BEGIN|END)?')
PAREN = re.compile(r'\(([^)]*)\)')
BANNED = ("gst/", "gstreamer", "opencv")
MPP_BARE = re.compile(r'(rk_[a-z0-9_]+|vpu(_api)?|mpp_[^/]*)\.h')
CYRILLIC = re.compile(r'[\u0400-\u04FF]')
EVO_LEAK = re.compile(r'(?:bioneuroncore/evolution/|orchestrator_evolution)')
PIPER_DOMAINS = (
    "core/", "platform/", "config/", "media/", "sys/",
    "source/", "npu/", "audio/", "speech/", "app/", "biocore/",
    "net/", "render/",
)

SLEEP = re.compile(r'\b(sleep_for|sleep_until|usleep|nanosleep|clock_nanosleep|sched_yield)\s*\('
                   r'|\bthis_thread\s*::\s*(yield)\s*\(|(?<!\w)::\s*(sleep)\s*\(')
THREAD = re.compile(r'\bstd\s*::\s*(thread|jthread|async)\b(?!\s*::)|\b(pthread_create)\s*\(')
PROCESS = re.compile(r'(?<![\w.>])(?:::\s*|std\s*::\s*)?'
                     r'(fork|vfork|execve?|execvpe?|execveat|execlp?|execle|posix_spawnp?|popen|system)\s*\(')
STRING = re.compile(r'"(?:[^"\\]|\\.)*"')

findings = []  # (path, line, rule, detail, message)
NEVER = ("nolint-range", "nolint-blanket", "no-cyrillic", "no-evolution-leak", "piper-isolation")


def add(path, line, rule, detail, message):
    findings.append((path, line, rule, detail, message))


def glob_re(entry):
    return re.compile(".*".join(re.escape(p) for p in entry.split("*")))


def check_nolint(rel, n, text):
    marks = list(NOLINT.finditer(text))
    for i, m in enumerate(marks):
        kind = m.group(1) or ""
        after = text[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        paren = PAREN.match(after)
        if paren is None:
            if kind == "BEGIN":
                add(rel, n, "nolint-range", "*",
                    "NOLINTBEGIN / NOLINTEND cannot switch a project rule off: NOLINT or NOLINTNEXTLINE at the site")
            elif kind != "END":
                add(rel, n, "nolint-blanket", "",
                    "NOLINT without a check list (clang-tidy reads one anywhere in a line, prose too) "
                    "switches the custom checks off")
            continue
        entries = [c.strip() for c in paren.group(1).split(",") if c.strip()]
        custom = [c for c in entries if any(glob_re(c).fullmatch(name) for name in POLICED)]
        if kind in ("BEGIN", "END"):
            for c in custom:
                add(rel, n, "nolint-range", c,
                    "NOLINTBEGIN / NOLINTEND cannot switch a project rule off: NOLINT or NOLINTNEXTLINE at the site")
            continue
        for c in custom:
            add(rel, n, "nolint", c, "a project rule switched off: only at the sites of scripts/rules_allow.txt")
        if custom and not re.match(r'\s*:\s*\S', after[paren.end():]):
            add(rel, n, "nolint-reason", ",".join(custom), "a NOLINT of a project rule needs ': <reason>' after it")


def check_threads(rel, n, text):
    code = STRING.sub('""', text).split("//", 1)[0]
    for m in SLEEP.finditer(code):
        add(rel, n, "polling-sleep", next(g for g in m.groups() if g),
            "a thread blocks on an event, it does not poll with a sleep (CONTRIBUTING, Long-lived threads)")
    for m in THREAD.finditer(code):
        add(rel, n, "bare-thread", next(g for g in m.groups() if g),
            "use JoiningThread or StackThread, started once (CONTRIBUTING, Long-lived threads)")
    for m in PROCESS.finditer(code):
        add(rel, n, "child-process", m.group(1),
            "the runtime spawns no process: services are long-lived and talk over IPC (CONTRIBUTING, Long-lived)")


def check_file(rel, path):
    if rel.endswith(".h"):
        add(rel, 1, "header-ext", "", "headers use .hpp, no .h (CONTRIBUTING, Header extensions)")
    core = rel.startswith("include/core/") or rel.startswith("src/core/")
    check_evo = not rel.startswith("modules/seed_evolve/")
    seen_quote = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            text = line.rstrip("\r\n")
            if len(text) > MAX_COLS:
                add(rel, n, "line-length", "", "%d columns > %d" % (len(text), MAX_COLS))
            if check_evo and EVO_LEAK.search(text):
                add(rel, n, "no-evolution-leak", "", "evolution/ and orchestrator_evolution are restricted to modules/seed_evolve/")
            m = INC.match(text)
            if m:
                kind, target = m.group(1), m.group(2)
                if target.startswith(BANNED):
                    add(rel, n, "banned-include", target, "no GStreamer, no OpenCV")
                if target.startswith("rga/"):
                    add(rel, n, "sdk-include", target, "use the vendor librga headers (<im2d.h>, <rga.h>), not the distro rga/")
                if MPP_BARE.fullmatch(target):
                    add(rel, n, "sdk-include", target, "use <rockchip/...>")
                if kind == '"':
                    seen_quote = True
                elif seen_quote:
                    add(rel, n, "include-order", target, "system and SDK headers first, project headers last")
                if core and kind == "<" and target not in STD:
                    add(rel, n, "core-include", target, "core/ includes only the C++17 standard library")
                if core and kind == '"' and not target.startswith("core/"):
                    add(rel, n, "core-include", target, "core/ includes only core/*")
            if "NOLINT" in text:
                check_nolint(rel, n, text)
            if not rel.startswith(("tests/", "tools/")):
                check_threads(rel, n, text)


def check_piper_isolation(rel, path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            text = line.rstrip("\r\n")
            if EVO_LEAK.search(text):
                add(rel, n, "no-evolution-leak", "", "evolution/ and orchestrator_evolution are restricted to modules/seed_evolve/")
            m = INC.match(text)
            if not m:
                continue
            target = m.group(2)
            if target == "core/piper_framing.hpp":
                continue
            if target.startswith(PIPER_DOMAINS) or ".." in target or "/include/" in target:
                add(rel, n, "piper-isolation", target,
                    "modules/piper_worker/ may include only core/piper_framing.hpp from light_ai include/")


def check_cmake_evo(rel, path):
    if rel == "modules/seed_evolve/CMakeLists.txt":
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if EVO_LEAK.search(line):
                add(rel, n, "no-evolution-leak", "", "evolution/ and orchestrator_evolution are restricted to modules/seed_evolve/")


def list_text_files_for_u7():
    is_fixture = not os.path.exists(os.path.join(root, "scripts", "tidy_rules.yaml"))
    rels = []
    if not is_fixture:
        try:
            out = subprocess.check_output(["git", "-C", root, "ls-files", "-z", "."], stderr=subprocess.DEVNULL)
            for fb in out.split(b"\0"):
                if not fb:
                    continue
                rel = fb.decode("utf-8", "replace")
                if rel.startswith("tests/tidy_probe/"):
                    continue
                rels.append(rel)
            return sorted(rels)
        except Exception:
            pass
    for dirpath, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            rels.append(rel)
    return sorted(rels)


files = 0
HEADERS = (".hpp", ".h")
SOURCES = (".cpp",) + HEADERS
FIRST_PARTY_MODS = ("telemetry", "curiosity", "seed_evolve", "guard")

for top, suffixes in (("src", SOURCES), ("include", SOURCES), ("tests", SOURCES)):
    base = os.path.join(root, top)
    if not os.path.isdir(base):
        continue
    for dirpath, dirs, names in os.walk(base):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        if rel_dir == "tests/tidy_probe":
            dirs[:] = []
            continue
        dirs.sort()
        for name in sorted(names):
            if name.endswith(suffixes):
                files += 1
                rel = rel_dir + "/" + name
                check_file(rel, os.path.join(dirpath, name))

# modules/: first-party modules checked in full; other modules check .hpp/.h except piper_worker/
mod_root = os.path.join(root, "modules")
if os.path.isdir(mod_root):
    for dirpath, dirs, names in os.walk(mod_root):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        dirs.sort()
        parts = rel_dir.split("/")
        mod_name = parts[1] if len(parts) > 1 else ""
        for name in sorted(names):
            rel = rel_dir + "/" + name
            full = os.path.join(dirpath, name)
            if mod_name == "piper_worker":
                if name.endswith(SOURCES):
                    files += 1
                    check_piper_isolation(rel, full)
            elif mod_name in FIRST_PARTY_MODS:
                if name.endswith(SOURCES):
                    files += 1
                    check_file(rel, full)
            else:
                if name.endswith(HEADERS):
                    files += 1
                    check_file(rel, full)

# externals/biocore/{include,src}: first-party MIT contour (never third_party/)
for sub in ("externals/biocore/include", "externals/biocore/src"):
    base = os.path.join(root, sub)
    if not os.path.isdir(base):
        continue
    for dirpath, dirs, names in os.walk(base):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        dirs.sort()
        for name in sorted(names):
            if name.endswith(SOURCES):
                files += 1
                check_file(rel_dir + "/" + name, os.path.join(dirpath, name))

# Stage 1+ Bio-AI tools/*.cpp + DD oracle vector table (keep legacy tools/person_jitter.cpp exempt)
for rel in ("tools/bion_inspect.cpp", "tools/ocl_precompile.cpp", "tools/rga2_smoke.cpp", "tools/biocore_mali_bench.cpp",
            "tools/adex_tier1_bench.cpp", "tools/training_harness.cpp", "tools/adex_bottleneck_parity.cpp",
            "tools/ec_calib_bench.cpp", "tools/vision_closed_loop_bench.cpp", "tools/gen0_seed_writer.cpp",
            "tools/sdr_gate.cpp",
            "tools/learnability_probe.cpp",
            "tools/learnability_probe_lib.hpp",
            "tools/p4_context_probe.hpp",
            "tools/p6a_stdp_probe.hpp",
            "tools/p6d_random_probe.hpp",
            "tools/vocos_npu_smoke.cpp",
            "tools/vocos_npu_smoke_lib.hpp",
            "tools/dd_math/dd_oracle_vectors.hpp"):
    full = os.path.join(root, rel)
    if os.path.isfile(full):
        files += 1
        check_file(rel, full)

# CMakeLists.txt evolution-leak check
for dirpath, dirs, names in os.walk(root):
    rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
    if rel_dir in ("build", "venv", "tests/tidy_probe", "externals/biocore/third_party"):
        dirs[:] = []
        continue
    dirs[:] = [d for d in sorted(dirs) if d not in (".git", "build", "venv")]
    if "CMakeLists.txt" in names:
        rel = "CMakeLists.txt" if rel_dir == "." else rel_dir + "/CMakeLists.txt"
        check_cmake_evo(rel, os.path.join(dirpath, "CMakeLists.txt"))

# Directive U7: no-cyrillic across tracked text files
for rel in list_text_files_for_u7():
    if rel == "scripts/rules_lint.sh":
        continue
    full = os.path.join(root, rel)
    try:
        raw = open(full, "rb").read()
    except OSError:
        continue
    if b"\x00" in raw:
        continue
    for n, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        if CYRILLIC.search(line):
            add(rel, n, "no-cyrillic", "", "Cyrillic characters (U+0400..U+04FF) are forbidden in tracked files (U7)")
            break

allow_path = os.path.join(root, "scripts", "rules_allow.txt")
allow = []
if os.path.exists(allow_path):
    with open(allow_path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            parts = line.split("#", 1)[0].split()
            if parts:
                allow.append([(parts[0], parts[1] if len(parts) > 1 else "", " ".join(parts[2:])), n, False])

out = []
allowed = 0
for path, line, rule, detail, message in sorted(findings, key=lambda x: (x[0], x[1], x[2], x[3])):
    for a in allow:
        if not a[2] and a[0] == (path, rule, detail) and rule not in NEVER:
            a[2] = True
            allowed += 1
            break
    else:
        out.append("%s:%d: %s%s -- %s" % (path, line, rule, ": " + detail if detail else "", message))
for key, n, used in allow:
    if key[1] in NEVER:
        out.append("scripts/rules_allow.txt:%d: not allowable: %s -- a NOLINT range or a blanket NOLINT is never allowed"
                   % (n, " ".join(k for k in key if k)))
    elif not used:
        out.append("scripts/rules_allow.txt:%d: stale: %s -- matches no finding" % (n, " ".join(k for k in key if k)))
for line in out:
    print(line)
verdict = "FAIL" if out else "PASS"
print("rules-lint: %s (%d files, %d findings, %d allowed by scripts/rules_allow.txt)" % (verdict, files, len(out), allowed))
sys.exit(1 if out else 0)
PYEOF
