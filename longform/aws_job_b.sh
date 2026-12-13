# Start-up script body for an A10G scoring machine: waits for adapter version 4, then runs each scoring stage no other
# machine has claimed. Same signed links as aws_job.sh; no token. Launch on g5 only.
shutdown -h +1260   # up to 12 h waiting for the adapter, then about 8 h of scoring
export HOME=/root DEBIAN_FRONTEND=noninteractive
LOG=/var/log/adaption-v4b.log
exec > >(tee -a $LOG > /dev/console) 2>&1
say(){ echo "EVAL $(date -u +%H:%M) $*"; }
up(){ curl -s -f -X PUT --upload-file "$1" "$2" && say "uploaded $1" || say "UPLOAD-FAILED $1"; }
say start-b; nvidia-smi --query-gpu=name,memory.total --format=csv
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=/root/.local/bin:$PATH
mkdir -p /opt/e && cd /opt/e && curl -sf -o score.py "$GET_SCORE"
for i in $(seq 1 144); do curl -sf -o adapter.tar.gz "$GET_ADAPTER" && break; sleep 300; done   # up to 12 h
[ -s adapter.tar.gz ] || { say "NO ADAPTER"; shutdown -h now; exit 1; }
tar -xzf adapter.tar.gz && ls -la adapter score.py
run(){ local name=$1 url=$2; shift 2; say "stage $name begin"; mkdir -p /opt/e/out/$name
  env OUT_DIR=/opt/e/out/$name "$@" uv run --with absl-py score.py Qwen/Qwen3.5-4B > /opt/e/$name.log 2>&1; local code=$?
  grep -E '^(SUMMARY|BASELINE END)' /opt/e/$name.log; say "stage $name exit=$code"; cp /opt/e/$name.log /opt/e/out/$name/full.log
  tar -czf /opt/e/$name.tar.gz -C /opt/e/out $name && up /opt/e/$name.tar.gz "$url"; up $LOG "$PUT_LOGB"; }
A="ADAPTER=/opt/e/adapter LABEL=v4-plainlora"
claimed(){ curl -sf -r 0-0 -o /dev/null "$1"; }
claim(){ echo x > /opt/e/c && up /opt/e/c "$1"; }
claimed "$GET_CLAIMG" || { claim "$PUT_CLAIMG"; run v4-ground "$PUT_GROUND" CONFIG=indicifeval-ground "ARMS=plain penalty" $A; }
claimed "$GET_CLAIMT" || { claim "$PUT_CLAIMT"; run v4-trans "$PUT_TRANS" "ARMS=penalty plain" $A; }
claimed "$GET_CLAIMH" || { claim "$PUT_CLAIMH"; run v4-ifevalhi "$PUT_HI" CONFIG=ifeval-hi "ARMS=plain penalty" $A
                           run base-ifevalhi-penalty "$PUT_HIBASE" CONFIG=ifeval-hi ARMS=penalty; }
say ALL-DONE-B; up $LOG "$PUT_LOGB"; shutdown -h now
