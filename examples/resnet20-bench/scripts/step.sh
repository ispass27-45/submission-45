step() {
	local log=$1
	shift
	if ! "$@" >"$log" 2>&1; then
		tail -n 20 "$log" >&2
		echo "failed: $*; log in $log" >&2
		return 1
	fi
	rm -f "$log"
}

all_configs() {
	"$1/client" configs 2>/dev/null | grep -E '^[a-z0-9-]+$'
}
