#!/usr/bin/env bash
# Static analysis of the RCF-Front C++ packages (Week 13).
#   clang-tidy: profile ros2_ws/.clang-tidy (findings are errors), every source file in ros2_ws/src/rcf_*/src that the
#               colcon build compiled, with that build's flags (compile_commands.json);
#   cppcheck:   warning/style/performance/portability on ros2_ws/src, suppressions in ros2_ws/cppcheck_suppressions.txt.
# Needs a colcon build with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON first (BUILD_BASE, default ros2_ws/build).
# Prints the findings, a count per check and per file, and exits 1 on any finding. LOG=<file> keeps the full output.
# Example (CI): bash tools/ci/static_analysis.sh
set -u
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
BUILD_BASE=${BUILD_BASE:-ros2_ws/build}
LOG=${LOG:-/tmp/static_analysis.log}
TIDY=$(command -v clang-tidy || command -v clang-tidy-14)
: > "$LOG"
echo "clang-tidy: $($TIDY --version | grep -m1 -o 'version [0-9.]*'), cppcheck: $(cppcheck --version)"
nfiles=0
for db in "$BUILD_BASE"/rcf_*/compile_commands.json; do
  files=$(python3 - "$db" <<'PY'
import json, sys
seen = set()
for e in json.load(open(sys.argv[1])):
    f = e["file"]
    rest = f.split("/ros2_ws/src/", 1)[-1] if "/ros2_ws/src/" in f else ""
    if rest.startswith("rcf_") and "/src/" in "/" + rest.split("/", 1)[-1]:
        seen.add(f)
print("\n".join(sorted(seen)))
PY
)
  for f in $files; do
    nfiles=$((nfiles + 1))
    "$TIDY" -quiet -p "$(dirname "$db")" --extra-arg=-Wno-unknown-warning-option "$f" >> "$LOG" 2>/dev/null
  done
done
(cd ros2_ws/src && cppcheck --enable=warning,style,performance,portability --std=c++17 --inline-suppr --quiet \
   --suppressions-list=../cppcheck_suppressions.txt $(for d in rcf_*/include; do echo "-I $d"; done) \
   --template='{file}:{line}:{column}: cppcheck: {message} [cppcheck-{id}]' . ) >> "$LOG" 2>&1
python3 - "$LOG" "$nfiles" "$ROOT" <<'PY'
import collections, re, sys
log, nfiles, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
seen, by_check, by_file = set(), collections.Counter(), collections.Counter()
for line in open(log, errors="replace"):
    m = re.match(r"(\S+?):(\d+):(\d+): (?:warning|error|cppcheck): (.*) \[([^\]]+)\]$", line.strip())
    if not m:
        continue
    f = m.group(1).split("/ros2_ws/src/")[-1]
    check = m.group(5).split(",")[0]
    key = (f, m.group(2), check)
    if key in seen:          # a header finding is reported once per including file
        continue
    seen.add(key)
    by_check[check] += 1
    by_file[f] += 1
    print(f"  {f}:{m.group(2)}: {m.group(4)} [{check}]")
print(f"files analysed by clang-tidy: {nfiles}; findings: {len(seen)}")
for c, n in by_check.most_common():
    print(f"  {n:4d}  {c}")
for f, n in by_file.most_common():
    print(f"  {n:4d}  {f}")
if nfiles == 0:
    print("STATIC ANALYSIS FAILED: no compile_commands.json found (build with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)")
    sys.exit(1)
if seen:
    print("STATIC ANALYSIS FAILED")
    sys.exit(1)
print("STATIC ANALYSIS OK")
PY
