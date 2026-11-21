#!/bin/bash
# Run a command with UCX pinned to this node's active InfiniBand port (tomdet
# and tomo4 also have a RoCE port on the GPFS network, which UCX must not use).
for d in /sys/class/infiniband/*; do
    for p in $d/ports/*; do
        if [ "$(cat $p/link_layer 2>/dev/null)" = InfiniBand ] && grep -q ACTIVE $p/state 2>/dev/null; then
            export UCX_NET_DEVICES=$(basename $d):$(basename $p); break 2
        fi
    done
done
exec "$@"
