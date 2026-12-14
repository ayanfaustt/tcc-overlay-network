#!/usr/bin/env bash
# Executa as replicações de um cenário, salva os CSVs e calcula as métricas.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
NS3_DIR="$HOME/w/ns-3-dev"
TARGET=overlay-sim
OUTPUT_DIR=res
SCENARIO=base
POLICIES=(direct static1 static2 greedy greedy-h ga)
N_SEEDS=30
SIM_TIME=80
GA_HISTORY=40
SWITCH_MS=15
LOSS_PENALTY=300
JITTER_PENALTY=1
GREEDY_HYSTERESIS=15
CONVERGENCE_S=10.0
EXPORT_CORE=auto
DRY_RUN=0
CHECKS_ONLY=0
SKIP_CHECKS=0

usage() {
  cat <<'HELP'
bash scripts/exec.sh --cenario base --saida res_base

  -c, --cenario          base (padrão), perda ou falha
  -o, --saida            diretório de resultados relativo ao NS-3 ou absoluto
  -p, --politicas        "direct static1 static2 greedy greedy-h ga"
  -n, --sementes         replicações por política (30)
  -t, --sim-time         duração da simulação em segundos (80)
  -g, --ga-history       tamanho do histórico do AG (40)
  -d, --ns3-dir          diretório do NS-3 ($HOME/w/ns-3-dev)
  -a, --alvo             programa do NS-3 (overlay-sim)
      --troca-ms         penalidade por troca (15)
      --histerese-gulosa limiar da greedy-h em ms (15)
      --penal-perda      penalidade por perda (300)
      --penal-jitter     penalidade por jitter (1)
      --convergencia     segundos até a reconvergência no cenário falha (10)
      --exportar-nucleo  auto (padrão), nao ou caminho do arquivo .brite
      --dry-run          mostra os comandos sem executar simulações
      --so-checagens     executa apenas as checagens iniciais
      --pular-checagens  inicia diretamente as replicações
  -h, --help             exibe esta ajuda
HELP
}

while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY_RUN=1; shift; continue ;;
    --so-checagens) CHECKS_ONLY=1; shift; continue ;;
    --pular-checagens) SKIP_CHECKS=1; shift; continue ;;
  esac
  if [[ -z ${2-} || $2 == --* ]]; then
    echo "Falta um valor para '$1'. Consulte --help." >&2
    exit 2
  fi
  case "$1" in
    -c|--cenario) SCENARIO=$2 ;;
    -o|--saida) OUTPUT_DIR=$2 ;;
    -p|--politicas) read -ra POLICIES <<< "$2" ;;
    -n|--sementes) N_SEEDS=$2 ;;
    -t|--sim-time) SIM_TIME=$2 ;;
    -g|--ga-history) GA_HISTORY=$2 ;;
    -d|--ns3-dir) NS3_DIR=$2 ;;
    -a|--alvo) TARGET=$2 ;;
    --troca-ms) SWITCH_MS=$2 ;;
    --histerese-gulosa) GREEDY_HYSTERESIS=$2 ;;
    --penal-perda) LOSS_PENALTY=$2 ;;
    --penal-jitter) JITTER_PENALTY=$2 ;;
    --convergencia) CONVERGENCE_S=$2 ;;
    --exportar-nucleo) EXPORT_CORE=$2 ;;
    *) echo "Opção desconhecida '$1'. Consulte --help." >&2; exit 2 ;;
  esac
  shift 2
done

if [[ $EXPORT_CORE == auto ]]; then EXPORT_CORE="$OUTPUT_DIR/nucleo.brite"; fi
if [[ ! $N_SEEDS =~ ^[1-9][0-9]*$ || ${#POLICIES[@]} == 0 ]]; then
  echo "Informe ao menos uma política e um número positivo de sementes." >&2
  exit 2
fi
for policy in "${POLICIES[@]}"; do
  case "$policy" in
    direct|static1|static2|greedy|greedy-h|ga) ;;
    *) echo "Política inválida '$policy'. Consulte --help." >&2; exit 2 ;;
  esac
done

SCENARIO_ARGS=(
  --backgroundRateFraction=1.05 --backgroundOnMean=1.5 --backgroundOffMean=1.5
  --backgroundStartS=5 --backgroundStopS=78
)
case "$SCENARIO" in
  base) ;;
  perda)
    SCENARIO_ARGS+=(
      --backgroundPop1RateFraction=0 --backgroundPop2RateFraction=0
      --directDelayStartS=0 --directLossStartS=0
      --pop1LossStartS=30 --pop1LossRate=0.25 --pop1LossEndS=60
    ) ;;
  falha)
    SCENARIO_ARGS+=(
      --directDelayStartS=0 --directLossStartS=0
      --failureStartS=35 --failureTarget=direct
      --convergenceS="$CONVERGENCE_S" --failureEndS=55
    ) ;;
  *) echo "Cenário inválido '$SCENARIO'. Use base, perda ou falha." >&2; exit 2 ;;
esac

run_args() {
  local policy=$1 seed=$2 fixed_path=1
  case "$policy" in
    static1|static2) fixed_path=${policy#static}; policy=static ;;
  esac
  echo "$TARGET --simTime=$SIM_TIME --gaHistory=$GA_HISTORY" \
       "--gaSwitchPenalty=$SWITCH_MS --gaLossPenalty=$LOSS_PENALTY" \
       "--gaJitterPenalty=$JITTER_PENALTY --greedyHysteresisMs=$GREEDY_HYSTERESIS" \
       "--policy=$policy --fixedPath=$fixed_path --seed=$seed" "${SCENARIO_ARGS[*]}"
}

print_commands() {
  local policy
  for policy in "${POLICIES[@]}"; do
    printf '  %-10s ./ns3 run "%s"\n' "$policy" "$(run_args "$policy" "$1")"
  done
}

total=$((${#POLICIES[@]} * N_SEEDS))
echo "Cenário $SCENARIO | Sementes por política = $N_SEEDS | Execuções = $total"
if ((DRY_RUN)); then
  print_commands 1
  if [[ $EXPORT_CORE != nao ]]; then
    printf '  %-10s ./ns3 run "%s --exportCore=%s"\n' nucleo "$TARGET" "$EXPORT_CORE"
  fi
  exit 0
fi

cd -- "$NS3_DIR"
if ((!SKIP_CHECKS)); then
  for seed in 1 2; do
    output=$(./ns3 run "$(run_args ga "$seed")")
    topology[seed]=$(sed -n '/Place seed used\|Enlace a degradar/p' <<< "$output")
    cost[seed]=$(sed -n '/Ativa  :/p' <<< "$output")
  done
  if [[ $SCENARIO == falha && $output == *"alvo direct"*"relay inalcancavel"* ]]; then
    echo "Aviso: o simulador tratou a rota direta como relay e não programou a reconvergência. Confira scratch/$TARGET.cc." >&2
  fi
  if [[ -z ${topology[1]} || ${topology[1]} != "${topology[2]}" ]]; then
    echo "Não foi possível confirmar a mesma topologia nas duas sementes." >&2
    exit 1
  fi
  if [[ -z ${cost[1]} || -z ${cost[2]} ]]; then
    echo "Aviso: não foi possível comparar os custos do AG." >&2
  elif [[ ${cost[1]} == "${cost[2]}" ]]; then
    echo "As duas sementes produziram o mesmo custo e número de trocas do AG." >&2
    exit 1
  fi
  if [[ $output =~ ttl=([0-9]+) ]]; then
    echo "Ping com $((65 - BASH_REMATCH[1])) saltos fim a fim."
  else
    echo "Aviso: TTL ausente na saída do simulador." >&2
  fi
fi
if ((CHECKS_ONLY)); then exit 0; fi

mkdir -p -- "$OUTPUT_DIR"
if [[ $EXPORT_CORE != nao ]]; then
  if ! ./ns3 run "$TARGET --exportCore=$EXPORT_CORE" > "$OUTPUT_DIR/nucleo.log" 2>&1; then
    echo "Falha ao exportar a topologia. Consulte $OUTPUT_DIR/nucleo.log." >&2
  fi
fi

{
  echo "Gerado por exec.sh em $(date -Iseconds)"
  echo "host:       $(hostname)"
  echo "ns-3:       $NS3_DIR ($(cat VERSION 2>/dev/null || echo '?'))"
  echo "alvo:       $TARGET"
  echo "politicas:  ${POLICIES[*]}"
  echo "sementes:   1..$N_SEEDS"
  echo "cenario:    $SCENARIO"
  if [[ $SCENARIO == falha ]]; then echo "convergencia: $CONVERGENCE_S s"; fi
  echo "troca:      $SWITCH_MS ms"
  echo "penalPerda: $LOSS_PENALTY ms por unidade de perda"
  echo "penalJitter: $JITTER_PENALTY ms por ms de jitter"
  if [[ " ${POLICIES[*]} " == *" greedy-h "* ]]; then
    echo "histereseGulosa: $GREEDY_HYSTERESIS ms"
  fi
  echo "nucleo:     $EXPORT_CORE"
  echo
  echo "comando de cada politica (semente S):"
  print_commands S
} > "$OUTPUT_DIR/PARAMETROS.txt"

done_count=0
failures=0
for policy in "${POLICIES[@]}"; do
  dir="$OUTPUT_DIR/$policy"
  mkdir -p -- "$dir"
  for ((seed=1; seed<=N_SEEDS; seed++)); do
    printf '[%3d/%3d] %-10s semente %d\n' "$((++done_count))" "$total" "$policy" "$seed"
    log="$dir/log$seed.txt"
    rm -f data.csv client_data.csv probes.csv switches.csv ga_evolution.csv summary.csv
    if ! ./ns3 run "$(run_args "$policy" "$seed")" > "$log" 2>&1 ||
       [[ ! -s data.csv || ! -s client_data.csv ]]; then
      echo "Rodada incompleta. Consulte $log." >&2
      failures=$((failures + 1))
      continue
    fi
    cp data.csv "$dir/rep$seed.csv"
    cp client_data.csv "$dir/client_data$seed.csv"
    for name in probes switches summary; do
      if [[ -s $name.csv ]]; then cp "$name.csv" "$dir/$name$seed.csv"; fi
    done
    if [[ -s ga_evolution.csv ]]; then cp ga_evolution.csv "$dir/ga$seed.csv"; fi
    if [[ ! -s summary.csv ]]; then echo "Aviso: summary.csv ausente em $log." >&2; fi
  done
done

if ((failures)); then
  echo "$failures de $total execuções falharam. Resultados incompletos." >&2
  exit 1
fi
python3 "$SCRIPT_DIR/metrics.py" "$OUTPUT_DIR" --p95 --limiar-falha 0.3 \
    --csv "$OUTPUT_DIR/metricas.csv"
echo "Resultados em $OUTPUT_DIR/"
