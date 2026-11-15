#!/usr/bin/env bash
# Passo 11: comandi della sezione 5.1 di cate/PROTOCOLLO_TEST.md, nell'ordine, con il controllo degli hash prima di ognuno.
cd /c/Users/andre/Desktop/Ambulanze_v2_test11/AmbulanzeASL || exit 9
export PYTHONIOENCODING=utf-8
PY=/c/Users/andre/Desktop/Ambulanze/venv/Scripts/python.exe
LOG=C:/Users/andre/AppData/Local/Temp/claude/951a61f6026a4e34/945d9045-cb50-4634-9d9a-a39be8e3aec7/scratchpad/test_log
mkdir -p $LOG
CMDS=(
"cate.experiments.final_effects hash --controlla"
"cate.experiments.gate --split test --via-test --n 150"
"cate.experiments.baselines --split test --via-test"
"cate.experiments.oracle_costs lancia --split test --via-test --n 150"
"cate.experiments.oracle_costs valuta --split test --via-test --n 150"
"cate.experiments.final_effects prevedi --split test --via-test"
"cate.experiments.final_effects costi --split test --via-test"
"cate.experiments.final_effects valuta --split test --via-test"
"cate.experiments.model_plans piani --split test --via-test --fonte veri --n 150"
"cate.experiments.model_plans piani --split test --via-test --fonte punto_medio --n 150"
"cate.experiments.model_plans piani --split test --via-test --fonte cmgp_filtro --n 150"
"cate.experiments.model_plans piani --split test --via-test --fonte rf_filtro --n 150"
"cate.experiments.model_plans piani --split test --via-test --fonte grf_filtro --n 150"
"cate.experiments.model_plans riepilogo --split test --via-test --n 150"
"cate.experiments.model_plans confronto --split test --via-test --n 150"
"cate.experiments.oracle_costs confronto --split test --via-test --n 150"
)
i=0
for c in "${CMDS[@]}"; do
  i=$((i+1))
  if [ $i -gt 1 ]; then
    $PY -m cate.experiments.final_effects hash --controlla >> $LOG/hash.log 2>&1 || { echo "[$i] STOP: hash diversi prima di: $c" | tee -a $LOG/esito.log; exit 2; }
  fi
  t0=$(date +%s)
  echo "[$i] $(date '+%H:%M:%S') inizio: python -m $c" >> $LOG/esito.log
  $PY -m $c > $LOG/passo_$(printf %02d $i).log 2>&1
  rc=$?
  echo "[$i] $(date '+%H:%M:%S') fine: codice $rc, $(( $(date +%s)-t0 )) s" >> $LOG/esito.log
  if [ $rc -ne 0 ]; then echo "[$i] STOP: comando fallito" >> $LOG/esito.log; exit 1; fi
done
echo "[OK] tutti i 16 comandi finiti" >> $LOG/esito.log
