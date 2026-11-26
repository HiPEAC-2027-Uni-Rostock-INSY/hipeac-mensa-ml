#!/usr/bin/env bash

# Mensa canonicalization driver.
# Runs the stdlib-only converter (schema v3), validates loudly, writes the
# validation/merge report (data/reports/mensa-validation.md) and formats the canonical
# JSON into data/canonical/mensa.json.
#
# The menu_context merge rule is selected with --veg-label-mode (default
# strict). --out selects the canonical target and is resolved relative
# to the repo root, so both canonicals can be generated, e.g.
#   ./generate_mensa_json.sh
#       -> data/canonical/mensa.json                (strict / vegfix, default)
#   ./generate_mensa_json.sh --veg-label-mode first \
#       --out data/canonical/mensa-standard.json
#       -> earlier standard canonical
#
# For a scratch/other working tree use the converter directly, e.g.
#   python3 mensa_csv_to_json_conv.py --csv-dir DIR --out FILE --report FILE

exec="./mensa_csv_to_json_conv.py"
embedexec="./generate_mensa_embeddings.py"
goal="../../../data/canonical/mensa.json"
report="../../../data/reports/mensa-validation.md"

help="script for mensa data conversion. usage: [-h] [-k] [-e] [--veg-label-mode strict|first] [--out FILE],   h: show this help, k: keep otherwise temporary output.json, e: additionally generate component embeddings (requires sentence-transformers)"

# resolve everything relative to this script's location,
# so it can be run from anywhere in the repo
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

removeout=true
embed=false
veg_label_mode=strict
out=""
while [ $# -gt 0 ]; do
	arg="$1"
	case "$arg" in
	-h | --help)
		echo "$help"
		exit 0
		;;
	-k | --keep)
		removeout=false
		;;
	-e | --embed)
		embed=true
		;;
	--veg-label-mode)
		veg_label_mode="$2"
		shift
		;;
	--veg-label-mode=*)
		veg_label_mode="${arg#*=}"
		;;
	--out)
		out="$2"
		shift
		;;
	--out=*)
		out="${arg#*=}"
		;;
	-[hke]*)
		# combined short flags, e.g. -ke (keeps the old getopts behaviour)
		chars="${arg#-}"
		while [ -n "$chars" ]; do
			c="${chars%"${chars#?}"}"
			chars="${chars#?}"
			case "$c" in
			h)
				echo "$help"
				exit 0
				;;
			k)
				removeout=false
				;;
			e)
				embed=true
				;;
			*)
				echo "Unknown option: -$c" >&2
				echo "$help" >&2
				exit 1
				;;
			esac
		done
		;;
	*)
		echo "Unknown option: $arg" >&2
		echo "$help" >&2
		exit 1
		;;
	esac
	shift
done

if [ -n "$out" ]; then
	case "$out" in
	/*)
		goal="$out"
		;;
	*)
		goal="$REPO_ROOT/$out"
		;;
	esac
fi

echo "running $exec (veg-label-mode=$veg_label_mode)"
python3 $exec --veg-label-mode "$veg_label_mode" || exit 1

echo "formatting and writing into $goal"
python3 -m json.tool output.json >$goal

echo "validation + merge report: $report"

if [ "$removeout" = true ]; then
	echo "deleting output.json"
	rm output.json
else
	echo "keeping output.json"
fi

if [ "$embed" = true ]; then
	echo "running $embedexec"
	python3 $embedexec || exit 1
fi

echo "All done :)"
