# Start-up script body for the training machine (one GPU with bf16: A10G or L40S): train adapter version 4, then score it on an A10G. The machine holds no
# token or role: the lines above this body (written by longform/aws_urls.py, not kept in git) are two-day signed links
# to the inputs and outputs in a private bucket. Hard stop after 26 hours whatever happens.
shutdown -h +1560
export HOME=/root DEBIAN_FRONTEND=noninteractive
LOG=/var/log/adaption-v4.log
exec > >(tee -a $LOG > /dev/console) 2>&1
say(){ echo "EVAL $(date -u +%H:%M) $*"; }
up(){ curl -s -f -X PUT --upload-file "$1" "$2" && say "uploaded $1" || say "UPLOAD-FAILED $1"; }
say start; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=/root/.local/bin:$PATH
mkdir -p /opt/e && cd /opt/e
curl -sf -o plain_lora.py "$GET_TRAINER"; curl -sf -o train_aws.py "$GET_WRAPPER"; curl -sf -o score.py "$GET_SCORE"
# the machine may start before the training file is ready: install and download the model meanwhile, then wait for it
uv sync --script train_aws.py > /opt/e/sync.log 2>&1; say "train env exit=$?"
uv run --with huggingface_hub python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B')" > /opt/e/model.log 2>&1; say "model download exit=$?"
up $LOG "$PUT_LOG"
for i in $(seq 1 72); do curl -sf -o train.jsonl "$GET_ROWS" && break; rm -f train.jsonl; sleep 300; done   # up to 6 h
[ -s train.jsonl ] || { say "NO TRAINING FILE"; up $LOG "$PUT_LOG"; shutdown -h now; exit 1; }
ls -la; sha256sum plain_lora.py score.py train.jsonl; wc -l train.jsonl

say "train begin"
uv run train_aws.py plain_lora.py train.jsonl > /opt/e/train.log 2>&1; code=$?
grep -E '^(ROWS|HYPERPARAMS|TRAINED|FILES)|trainable' /opt/e/train.log; say "train exit=$code"
up /opt/e/train.log "$PUT_TRAINLOG"
[ -f /tmp/adapter/adapter_model.safetensors ] || { say "NO ADAPTER"; up $LOG "$PUT_LOG"; shutdown -h now; exit 1; }
mkdir -p /opt/e/adapter && cp /tmp/adapter/* /opt/e/adapter/ && tar -czf /opt/e/adapter.tar.gz -C /opt/e adapter && up /opt/e/adapter.tar.gz "$PUT_ADAPTER"

run(){ # name put-url env...
  local name=$1 url=$2; shift 2
  say "stage $name begin"; mkdir -p /opt/e/out/$name
  env OUT_DIR=/opt/e/out/$name "$@" uv run --with absl-py score.py Qwen/Qwen3.5-4B > /opt/e/$name.log 2>&1; local code=$?
  grep -E '^(SUMMARY|BASELINE END)' /opt/e/$name.log; say "stage $name exit=$code"
  cp /opt/e/$name.log /opt/e/out/$name/full.log
  tar -czf /opt/e/$name.tar.gz -C /opt/e/out $name && up /opt/e/$name.tar.gz "$url"
  up $LOG "$PUT_LOG"
}
A="ADAPTER=/opt/e/adapter LABEL=v4-plainlora"
# Scores only on an A10G, the GPU of every published number; each stage is claimed first, so any number of scoring
# machines (longform/aws_job_b.sh) split the work without repeating it.
claimed(){ curl -sf -r 0-0 -o /dev/null "$1"; }
claim(){ echo x > /opt/e/c && up /opt/e/c "$1"; }
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A10G; then
  claimed "$GET_CLAIMG" || { claim "$PUT_CLAIMG"; run v4-ground "$PUT_GROUND" CONFIG=indicifeval-ground "ARMS=plain penalty" $A; }  # rule 1
  claimed "$GET_CLAIMT" || { claim "$PUT_CLAIMT"; run v4-trans "$PUT_TRANS" "ARMS=penalty plain" $A; }                          # rules 2, 3
  claimed "$GET_CLAIMH" || { claim "$PUT_CLAIMH"; run v4-ifevalhi "$PUT_HI" CONFIG=ifeval-hi "ARMS=plain penalty" $A
                             run base-ifevalhi-penalty "$PUT_HIBASE" CONFIG=ifeval-hi ARMS=penalty; }
else say "trained on $(nvidia-smi --query-gpu=name --format=csv,noheader): scoring left to A10G machines"; fi
say ALL-DONE; up $LOG "$PUT_LOG"; shutdown -h now
