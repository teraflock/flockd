#!/usr/bin/env bash
# Update flockd and tera on Linux nodes over SSH, one node at a time.
#
#   scripts/update-nodes.sh [-n] [-v VERSION] [-t SECONDS] HOST...
#
#   -n  check only: say what would happen, change nothing
#   -v  release to install, e.g. 0.12.1 (default: the latest)
#   -t  how long to wait for a node to load a model after the restart
#       (default 900: it may have to download its runtime again first)
#
# For nodes set up by install.sh and `tera up`: a systemd --user service whose
# binaries the SSH user owns. For .deb/.rpm installs use the package manager,
# on macOS `brew upgrade --cask tera`.
#
# A node is skipped, untouched, when it is already on the release, is serving
# requests, or has an NVIDIA driver that does not answer (flockd would come
# back on the CPU). The replaced binaries stay next to the new ones as
# flockd.prev and tera.prev, and are put back if the new version does not
# come up. One that runs but has not loaded a model in time is left on the new
# version, since going back would restart a slow download from zero. Either way
# the run stops there, so a bad release does not reach the rest.
set -euo pipefail

REPO=teraflock/flockd
check=0 ver="" wait=900
usage() { sed -n '2,/^set -euo/{/^#/s/^# \{0,1\}//p;}' "$0"; }
while getopts "nv:t:h" o; do
  case $o in
    n) check=1 ;;
    v) ver=${OPTARG#v} ;;
    t) wait=$OPTARG ;;
    h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] || { usage >&2; exit 2; }
case $wait in *[!0-9]* | "") echo "-t wants seconds" >&2; exit 2 ;; esac

if [ -z "$ver" ]; then
  ver=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" | sed 's|.*/tag/v||')
fi
case $ver in
  [0-9]*.[0-9]*.[0-9]*) ;;
  *) echo "could not resolve a release version (got '$ver')" >&2; exit 1 ;;
esac
case $ver in *[!0-9A-Za-z.-]*) echo "bad version '$ver'" >&2; exit 2 ;; esac

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10)

# fetch ARCH: download the release tarball once, checked against the
# release's checksums.txt (as install.sh does; not the cosign signature).
fetch() {
  local asset="flockd_${ver}_linux_$1.tar.gz" base="https://github.com/$REPO/releases/download/v$ver" want got
  [ -d "$tmp/$1" ] && return
  curl -fsSL -o "$tmp/$asset" "$base/$asset"
  curl -fsSL -o "$tmp/checksums.txt" "$base/checksums.txt"
  want=$(awk -v a="$asset" '$2 == a {print $1}' "$tmp/checksums.txt")
  if command -v sha256sum >/dev/null; then got=$(sha256sum "$tmp/$asset"); else got=$(shasum -a 256 "$tmp/$asset"); fi
  [ -n "$want" ] && [ "${got%% *}" = "$want" ] || { echo "checksum mismatch for $asset" >&2; return 1; }
  mkdir "$tmp/$1.part"
  tar -xzf "$tmp/$asset" -C "$tmp/$1.part" flockd tera
  mv "$tmp/$1.part" "$tmp/$1"
}

# Both run on the node, on stdin of `bash -s`. They never run flockd itself:
# before anything else it is a daemon, and an unknown argument starts one.
read -r -d '' PROBE <<'REMOTE' || true
set -u
want=$1
say() { echo "$1|$2|$3"; exit 0; } # verdict|bin dir|detail
[ "$(uname -s)" = Linux ] || say skip "" "not Linux: update it with its package manager"
bin=$(systemctl --user show flockd -p ExecStart --value 2>/dev/null | sed -n 's/.*path=\([^ ;]*\).*/\1/p')
[ -n "$bin" ] || say skip "" "no flockd systemd --user service"
dir=$(dirname "$bin")
[ -x "$dir/tera" ] || say skip "" "no tera next to $bin"
[ -w "$dir" ] && [ -O "$bin" ] || say skip "" "$dir is not ours to write: update it with its package manager"
status=$("$dir/tera" status 2>/dev/null) || say skip "" "flockd is not answering: see tera doctor"
have=$(awk '$1 == "version" {print $2; exit}' <<<"$status")
[ "$have" != "$want" ] || say current "$dir" "already on $want"
if command -v nvidia-smi >/dev/null && ! nvidia-smi >/dev/null 2>&1; then
  say skip "" "on $have, but nvidia-smi fails: flockd would come back on the CPU. Usually a driver update waiting for a reboot"
fi
busy=$(sed -n 's/.*in-flight \([0-9]*\).*/\1/p' <<<"$status" | head -1)
[ "${busy:-0}" = 0 ] || say skip "" "on $have, serving $busy request(s): try again later"
case $(uname -m) in
  x86_64) say amd64 "$dir" "$have" ;;
  aarch64 | arm64) say arm64 "$dir" "$have" ;;
  *) say skip "" "no build for $(uname -m)" ;;
esac
REMOTE

read -r -d '' INSTALL <<'REMOTE' || true
set -eu
want=$1 dir=$2 limit=$3
field() { "$dir/tera" status 2>/dev/null | awk -v k="$1" '$1 == k {print $2; exit}'; }
running() { field version; }
loaded() { "$dir/tera" status 2>/dev/null | grep -qE '^ +model .*\([1-9][0-9]* loaded\)'; }
# up VERSION: wait for the service to answer as VERSION with a model loaded.
# The state alone does not say so: a node whose runtime download failed is
# "yielded" or "serving" with 0 loaded. Returns 2 when it runs without a model.
up() {
  local end=$((SECONDS + limit)) st
  while [ $SECONDS -lt $end ]; do
    if [ "$(running)" = "$1" ] && loaded; then return 0; fi
    [ "$(systemctl --user is-active flockd)" != failed ] || return 1
    sleep 3
  done
  st=$(field state)
  if [ "$(running)" = "$1" ] && [ -n "$st" ] && [ "$st" != starting ]; then return 2; fi
  return 1
}
old=$(running)
for f in flockd tera; do
  chmod 755 "$dir/$f.new"
  cp -p "$dir/$f" "$dir/$f.prev"
done
# Rename, so a running binary is replaced and not written to.
for f in flockd tera; do mv -f "$dir/$f.new" "$dir/$f"; done
since=$(date '+%Y-%m-%d %H:%M:%S')
systemctl --user restart flockd || true
rc=0
up "$want" || rc=$?
if [ $rc = 2 ]; then
  echo "  $want is running but has loaded no model after ${limit}s; left in place. Its last log lines:"
  journalctl --user -u flockd --since "$since" -o cat --no-pager | tail -8 | sed 's/^/    /'
  exit 1
fi
if [ $rc = 0 ]; then
  echo "  updated $old -> $want in ${SECONDS}s"
  "$dir/tera" status | grep -E '^ +(state|model|runtime) '
  if [ -f "$HOME/.teraflock/node_creds.pem" ]; then
    for _ in $(seq 10); do
      if journalctl --user -u flockd --since "$since" -o cat --no-pager | grep -q 'tunnel session established'; then
        echo "  mesh       connected"; exit 0
      fi
      sleep 3
    done
    echo "  mesh       NOT connected yet: see tera doctor"
  else
    echo "  mesh       not enrolled"
  fi
  exit 0
fi
echo "  $want did not come up; its last log lines:"
journalctl --user -u flockd --since "$since" -o cat --no-pager | tail -15 | sed 's/^/    /'
for f in flockd tera; do cp -p "$dir/$f.prev" "$dir/$f.new"; mv -f "$dir/$f.new" "$dir/$f"; done
systemctl --user reset-failed flockd || true
systemctl --user restart flockd || true
rc=0
up "$old" || rc=$?
case $rc in
  0) echo "  put $old back; it is running" ;;
  2) echo "  put $old back; it is running but has loaded no model" ;;
  *) echo "  put $old back, but it is NOT answering" ;;
esac
exit 1
REMOTE

skipped=0
echo "flockd $ver"
for host in "$@"; do
  if ! line=$("${SSH[@]}" "$host" "bash -s -- $ver" <<<"$PROBE" | tail -1) || [ -z "$line" ]; then
    echo "$host: SKIPPED, no answer over SSH"; skipped=1; continue
  fi
  IFS='|' read -r verdict dir detail <<<"$line"
  case $verdict in
    current) echo "$host: $detail"; continue ;;
    amd64 | arm64) ;;
    *) echo "$host: SKIPPED, ${detail:-$line}"; skipped=1; continue ;;
  esac
  if [ $check = 1 ]; then echo "$host: would update $detail -> $ver in $dir"; continue; fi
  echo "$host: updating $detail -> $ver (waiting up to ${wait}s for it to load a model)"
  fetch "$verdict"
  for f in flockd tera; do
    "${SSH[@]}" "$host" "cat > '$dir/$f.new'" <"$tmp/$verdict/$f"
  done
  "${SSH[@]}" -o ServerAliveInterval=15 "$host" "bash -s -- $ver '$dir' $wait" <<<"$INSTALL" ||
    { echo "$host: FAILED; stopping here" >&2; exit 1; }
done
exit $skipped
