# a76_env.sh: sourced by build.sh, test.sh and tidy_run.sh, never run on its own.
# a76_resolve <label> <a76_slot.sh>: resolves BUILD_ON_A76 to 1 or 0, exports it, and sets LAUNCH (the compile and
# clang-tidy launcher: <a76_slot.sh> with 1, empty with 0). The values:
#   auto (default: unset or empty)  1 when `<a76_slot.sh> --check` passes; otherwise 0, with the reason printed on one
#                                   line of stdout: the run goes on, unpinned
#   1                               strict: the same check must pass
#   0                               no A76 slots, no check
# Returns 1 when the check fails with 1, 2 on any other value (both reported on stderr). Callers add `|| exit $?`:
# tidy_run.sh has no set -e. build.sh exports the resolved value, so its test.sh and tidy_run.sh never see auto:
# after auto -> 1 each of them repeats the check, strictly (it fails if light_ai was started during the build).
a76_resolve() {
  local label=$1 slot=$2 reason
  export BUILD_ON_A76="${BUILD_ON_A76:-auto}"
  case $BUILD_ON_A76 in
    auto)
      # inside `if`: a failing check must not end a caller under set -e
      if reason=$("$slot" --check 2>&1); then
        BUILD_ON_A76=1
      else
        BUILD_ON_A76=0
        echo "$label: BUILD_ON_A76=auto -> 0, unpinned: ${reason//$'\n'/ }"   # systemctl may list several units
      fi
      ;;
    1) "$slot" --check || return 1 ;;
    0) ;;
    *)
      echo "$label: bad BUILD_ON_A76='$BUILD_ON_A76' (auto, 1 or 0)" >&2
      return 2
      ;;
  esac
  LAUNCH=""
  if [ "$BUILD_ON_A76" = 1 ]; then LAUNCH=$slot; fi
  return 0
}
