#!/bin/bash
# Az egész rács futtatása egy paranccsal, leállás ellen védve.
#
#   ./scripts/run_grid.sh                 # grid.yaml, a háttérben, naplóval
#   ./scripts/run_grid.sh grid.yaml --mock   # gyors gépezet-teszt (mock LLM)
#
# - `caffeinate`: a gép nem alszik el futás közben (üresjárat, lemez,
#   rendszer). Töltőn legyen a laptop.
# - `nohup` + háttér: a terminál bezárása után is fut.
# - újraindító ciklus: ha a folyamat összeomlik (hálózat, Ollama), 60 mp
#   múlva ugyanazzal a paranccsal folytatja; a kész kombinációkat kihagyja.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate

GRID="${1:-grid.yaml}"
shift || true
LOG="grid_$(date +%Y%m%d_%H%M%S).log"

(
  attempt=0
  while true; do
    attempt=$((attempt + 1))
    echo "=== indítás #$attempt: $(date) ==="
    python scripts/run_grid.py --grid "$GRID" "$@" && break
    code=$?
    # 1 = néhány kombináció sikertelen volt; újrapróbáljuk, de legfeljebb 5-ször.
    if [ "$attempt" -ge 5 ]; then echo "=== 5 próbálkozás után leáll ==="; break; fi
    echo "=== kilépési kód $code, 60 mp múlva újraindul ==="
    sleep 60
  done
) > "$LOG" 2>&1 &
RUNNER_PID=$!

# a háttérfolyamatot alvásgátló alá tesszük
caffeinate -ims -w "$RUNNER_PID" &

echo "Elindult a háttérben (PID $RUNNER_PID). Napló: $LOG"
echo "Követés:   tail -f $LOG"
echo "Leállítás: pkill -f run_grid"
