#!/usr/bin/env bash
# Copy a local directory to a remote machine over SSH using rsync.
#
# Usage:
#   ./sync_to_server.sh            # real transfer
#   ./sync_to_server.sh --dry-run  # show what would be copied, change nothing

set -euo pipefail

# --- Edit these ------------------------------------------------------------
LOCAL_DIR="$HOME/path/to/my_folder"        # the directory you want to send
REMOTE_HOST="username@@spark-3f9c.byod.zhdk.ch"              # or just "my.url" if set in ~/.ssh/config
REMOTE_DIR="/home/username"    # where it should end up on the server
SSH_KEY="$HOME/.ssh/spark_ed25519"         # private key used for the connection
# ---------------------------------------------------------------------------

if [[ ! -f "$SSH_KEY" ]]; then
    echo "Error: SSH key '$SSH_KEY' not found." >&2
    exit 1
fi

# Use only this key (IdentitiesOnly avoids the server rejecting you after
# too many other keys from your agent have been tried first)
SSH_CMD=(ssh -i "$SSH_KEY" -o IdentitiesOnly=yes)

DRY_RUN=""
if [[ "${1:-}" == "--dry-run" || "${1:-}" == "-n" ]]; then
    DRY_RUN="--dry-run"
    echo ">>> Dry run: nothing will actually be copied."
fi

if [[ ! -d "$LOCAL_DIR" ]]; then
    echo "Error: local directory '$LOCAL_DIR' does not exist." >&2
    exit 1
fi

# Make sure the destination exists on the server
"${SSH_CMD[@]}" "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR'"

# -a  archive mode: recursive, keeps permissions, timestamps, symlinks
# -v  verbose: list files as they are transferred
# -z  compress during transfer
# -h  human-readable sizes
# --progress  show progress per file
# --partial   keep partially transferred files so interrupted runs can resume
rsync -avzh --progress --partial $DRY_RUN \
    -e "ssh -i \"$SSH_KEY\" -o IdentitiesOnly=yes" \
    --exclude '.DS_Store' \
    --exclude '.git/' \
    "$LOCAL_DIR" \
    "$REMOTE_HOST:$REMOTE_DIR/"

echo ">>> Done."
