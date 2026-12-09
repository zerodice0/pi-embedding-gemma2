#!/usr/bin/env bash
# Install the embedding server for the current user (Linux with systemd, or macOS with launchd).
#
# Creates a uv virtualenv (CPU-only torch on Linux, the default torch build on macOS), downloads the
# model, and writes the service files with your listen address and port. It does not start anything:
# the commands to run are printed at the end.
#
#   server/install.sh [--listen ADDR[,ADDR...]] [--port N] [--dir DIR] [--model ID] [--skip-model]
#                     [--units-dir DIR] [--skip-venv]
#
# --units-dir writes the service files there instead of the per-user systemd/launchd folder;
# --skip-venv only writes the service files (no virtualenv, no model).
#
# The server has no login: the address it listens on is the access control. Listen on loopback, or
# on the address of a private network such as a VPN; anyone who can reach the port can use the server.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LISTEN="127.0.0.1"
PORT="18765"
DIR="$HOME/.local/opt/eg-embed"
MODEL="google/embeddinggemma-2"
SKIP_MODEL=0
SKIP_VENV=0
UNITS_DIR=""

die() { echo "error: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
	case "$1" in
		--listen) LISTEN="${2:?--listen needs a value}"; shift 2 ;;
		--port) PORT="${2:?--port needs a value}"; shift 2 ;;
		--dir) DIR="${2:?--dir needs a value}"; shift 2 ;;
		--model) MODEL="${2:?--model needs a value}"; shift 2 ;;
		--skip-model) SKIP_MODEL=1; shift ;;
		--skip-venv) SKIP_VENV=1; shift ;;
		--units-dir) UNITS_DIR="${2:?--units-dir needs a value}"; shift 2 ;;
		-h|--help) sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
		*) die "unknown option: $1 (see --help)" ;;
	esac
done

case "$DIR" in /*) ;; *) die "--dir must be an absolute path: $DIR" ;; esac
case "$DIR" in ''|*[!A-Za-z0-9._/-]*) die "--dir may only contain letters, digits and . _ / - (it is written into the service files): $DIR" ;; esac
case "$MODEL" in ''|-*|*[!A-Za-z0-9._/-]*) die "--model may only contain letters, digits and . _ / - and must not start with - (it is written into the service files): $MODEL" ;; esac
case "$PORT" in ''|*[!0-9]*) die "--port must be a number" ;; esac
[ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || die "--port must be 1-65535"
for addr in ${LISTEN//,/ }; do
	case "$addr" in *[!0-9A-Za-z.:-]*|'') die "invalid listen address: $addr" ;; esac
done
OS="$(uname -s)"
case "$OS" in Linux|Darwin) ;; *) die "unsupported system: $OS" ;; esac

if [ "$OS" = "Darwin" ]; then
	LEGACY_LABEL="dev.pi-autolearn.eg-embed"
	LEGACY_PLIST="$HOME/Library/LaunchAgents/$LEGACY_LABEL.plist"
	if [ -e "$LEGACY_PLIST" ] || [ -L "$LEGACY_PLIST" ] || launchctl print "gui/$UID/$LEGACY_LABEL" >/dev/null 2>&1; then
		cat >&2 <<MSG
The previous LaunchAgent ($LEGACY_LABEL) is still registered or has a plist on disk.
To avoid both agents listening on the same port, remove the previous one first:

  launchctl bootout gui/\$UID/$LEGACY_LABEL  # if it is loaded
  rm -f "\$HOME/Library/LaunchAgents/$LEGACY_LABEL.plist"

Confirm the old process has exited, then run this installer again.
MSG
		exit 1
	fi
fi

[ "$SKIP_VENV" -eq 1 ] || command -v uv >/dev/null 2>&1 || die "uv is required (https://docs.astral.sh/uv/)"

if [ "$SKIP_VENV" -eq 0 ]; then
	echo "==> installing into $DIR"
	mkdir -p "$DIR"
	uv venv --quiet "$DIR/.venv"
	PY="$DIR/.venv/bin/python"
	if [ "$OS" = "Linux" ]; then
		uv pip install --quiet --python "$PY" torch --index-url https://download.pytorch.org/whl/cpu
	else
		uv pip install --quiet --python "$PY" torch
	fi
	uv pip install --quiet --python "$PY" sentence-transformers numpy
	cp "$HERE/eg_embed_server.py" "$DIR/eg_embed_server.py"

	if [ "$SKIP_MODEL" -eq 0 ]; then
		echo "==> downloading $MODEL (some models need a Hugging Face login: run 'hf auth login' first)"
		EG_INSTALL_MODEL="$MODEL" "$PY" - <<'PYEOF'
import os
from sentence_transformers import SentenceTransformer

SentenceTransformer(os.environ["EG_INSTALL_MODEL"], device="cpu", config_kwargs={"vision_config": None, "audio_config": None})
print("model ready")
PYEOF
	fi
fi

hostport() { # ADDR -> ADDR:PORT, with an IPv6 address in brackets
	case "$1" in *:*) printf '[%s]:%s' "$1" "$PORT" ;; *) printf '%s:%s' "$1" "$PORT" ;; esac
}

render() { # render TEMPLATE OUTPUT: replace the @NAME@ placeholders
	local text
	text="$(<"$1")"
	text="${text//@INSTALL_DIR@/$DIR}"
	text="${text//@MODEL@/$MODEL}"
	text="${text//@PORT@/$PORT}"
	text="${text//@LOG_FILE@/${LOG_FILE:-}}"
	text="${text//@LISTEN_LINES@/${LISTEN_LINES:-}}"
	text="${text//@LISTENERS@/${LISTENERS:-}}"
	mkdir -p "$(dirname "$2")"
	printf '%s\n' "$text" > "$2"
}

if [ "$OS" = "Linux" ]; then
	UNITS="${UNITS_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user}"
	LISTEN_LINES=""
	for addr in ${LISTEN//,/ }; do
		LISTEN_LINES+="ListenStream=$(hostport "$addr")"$'\n'
	done
	LISTEN_LINES="${LISTEN_LINES%$'\n'}"
	render "$HERE/systemd/eg-embed.socket.in" "$UNITS/eg-embed.socket"
	render "$HERE/systemd/eg-embed.service.in" "$UNITS/eg-embed.service"
	cat <<MSG

Installed. Nothing is running yet. To start the socket (the server starts on the first request and
exits after 15 idle minutes):

  systemctl --user daemon-reload
  systemctl --user enable --now eg-embed.socket
  # to keep it available after logout:  loginctl enable-linger "\$USER"

Then point pi at it:  /embedding setup  (or write the url into the agent dir's embedding.json)
  e.g. http://$(hostport "${LISTEN%%,*}")
MSG
else
	LABEL="dev.pi-embedding-gemma2.eg-embed"
	AGENTS="${UNITS_DIR:-$HOME/Library/LaunchAgents}"
	LOG_FILE="$HOME/Library/Logs/eg-embed.log"
	LISTENERS=""
	for addr in ${LISTEN//,/ }; do
		LISTENERS+=$'\t\t\t<dict>\n\t\t\t\t<key>SockNodeName</key>\n\t\t\t\t<string>'"$addr"$'</string>\n\t\t\t\t<key>SockServiceName</key>\n\t\t\t\t<string>'"$PORT"$'</string>\n\t\t\t\t<key>SockType</key>\n\t\t\t\t<string>stream</string>\n\t\t\t</dict>\n'
	done
	LISTENERS="${LISTENERS%$'\n'}"
	render "$HERE/launchd/$LABEL.plist.in" "$AGENTS/$LABEL.plist"
	cat <<MSG

Installed. Nothing is running yet. To register the agent (the server starts on the first request and
exits after 15 idle minutes):

  launchctl bootstrap gui/\$(id -u) "$AGENTS/$LABEL.plist"
  # to remove it later:  launchctl bootout gui/\$(id -u)/$LABEL

Then point pi at it:  /embedding setup  (or write the url into the agent dir's embedding.json)
  e.g. http://$(hostport "${LISTEN%%,*}")
MSG
fi
