#!/usr/bin/env bash
# Mounts the ARGUS DATABASES Drive folder read-only.
# Usage: bash scripts/drive.sh mount | unmount | status

MOUNT_DIR="$HOME/argus-drive"
REMOTE="gdrive:"

case "$1" in
  mount)
    if mountpoint -q "$MOUNT_DIR"; then
      echo "Already mounted at $MOUNT_DIR"
      exit 0
    fi
    mkdir -p "$MOUNT_DIR"
    rclone mount "$REMOTE" "$MOUNT_DIR" \
      --read-only \
      --vfs-cache-mode full \
      --vfs-cache-max-size 5G \
      --vfs-cache-max-age 1h \
      --daemon
    sleep 2
    if mountpoint -q "$MOUNT_DIR"; then
      echo "Mounted at $MOUNT_DIR"
      ls "$MOUNT_DIR"
    else
      echo "Mount failed"
      exit 1
    fi
    ;;
  unmount)
    if mountpoint -q "$MOUNT_DIR"; then
      fusermount3 -u "$MOUNT_DIR" && echo "Unmounted"
    else
      echo "Not mounted"
    fi
    ;;
  status)
    if mountpoint -q "$MOUNT_DIR"; then
      echo "Mounted at $MOUNT_DIR"
    else
      echo "Not mounted"
    fi
    ;;
  *)
    echo "Usage: bash scripts/drive.sh mount | unmount | status"
    exit 1
    ;;
esac