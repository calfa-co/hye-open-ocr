#!/usr/bin/env bash
# Runs hyocr on pages/ with each recognizer of $RECOGNIZERS and each layout
# of $LAYOUTS, for the check-platforms workflow: the texts go to
# out/GROUP/RECOGNIZER-LAYOUT/, time and memory to reports/, the Paddle used
# to setup-GROUP.txt. Arguments after GROUP go to `uv run`, e.g.
# --with paddlepaddle==3.3.1. Fails if a run fails.
#
#     bash scripts/check_platform.sh GROUP [UV_RUN_OPTION ...]

set -u
group=$1
shift
mkdir -p reports
uv run --no-sync "$@" python scripts/check_platform.py setup \
  | tee "setup-$group.txt"
status=0
for recognizer in $RECOGNIZERS; do
  for layout in $LAYOUTS; do
    name="$recognizer-$layout"
    echo "::group::$group $name"
    uv run --no-sync --with psutil python scripts/measure_run.py \
      --watch "out/$group/$name" --report "reports/$group-$name.txt" -- \
      uv run --no-sync "$@" hyocr pages --layout "$layout" \
      --recognizer "$recognizer" -f txt -o "out/$group/$name" || status=1
    echo "::endgroup::"
  done
done
exit $status
