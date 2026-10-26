#!/usr/bin/env bash
set -e
interface_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname -- "$interface_dir")"
qt_lib_dir="$interface_dir/qt-libs/root/usr/lib/x86_64-linux-gnu"
if [[ -d "$qt_lib_dir" ]]; then
    export LD_LIBRARY_PATH="$qt_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONFAULTHANDLER=1
exec "$project_dir/.venv-interface/bin/python" -u "$interface_dir/startup.py" "$@"
