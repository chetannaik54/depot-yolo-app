#!/usr/bin/env bash
# Teach the detector new objects on your own Linux server, or a Windows PC with Ubuntu (WSL). Footage never leaves it.
#
#   bash server.sh check     is this server suitable? (changes nothing)
#   bash server.sh setup     install everything into ~/depot-training (once, no administrator rights)
#   bash server.sh auto      do everything below by itself, whenever there is something new
#   bash server.sh shortcut  put an icon for that on the Windows desktop
#   bash server.sh connect NAME/REPO   send each report to your own PRIVATE GitHub repository
#   bash server.sh label     let the AI draw the first boxes on what is in ~/depot-training/raw
#   bash server.sh label again   the same, replacing AI boxes that you have not reviewed
#   bash server.sh review    open the page to check the boxes (Windows)
#   bash server.sh train     train on the reviewed photos, in the background
#   bash server.sh next      prepare the next photos to review, with the model trained so far
#   bash server.sh video     count objects in the clips in ~/depot-training/videos and compare with your count
#   bash server.sh tags      read the reel tags on the photos in ~/depot-training/tags   (tags raw: search raw instead)
#   bash server.sh stock     compare those tags with the stock list (.xlsx or .csv) in ~/depot-training/stock
#   bash server.sh live      watch live cameras: counts, alerts, truck loading, with a dashboard in your browser
#   bash server.sh second-look   install the small AI that checks alert pictures a second time (about 5 GB)
#   bash server.sh status    how far is the training?
#   bash server.sh stop      stop the training
#
# Optional: DEPOT_WORK=/other/folder   GPU=1   MODEL=yolo26m.pt   SIZE=960   EPOCHS=100   BATCH=8   YES=1 (ask nothing)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${DEPOT_WORK:-$HOME/depot-training}"
SYS="$WORK/.system"; PY="$SYS/env/bin/python"; RUN="$SYS/run"; LOG="$WORK/training.log"; PID="$SYS/train.pid"
export YOLO_CONFIG_DIR="$SYS/config" UV_PYTHON_INSTALL_DIR="$SYS/python"

WSL="${DEPOT_WSL:-}"; grep -qi microsoft /proc/version 2>/dev/null && WSL=1
say() { printf '%s\n' "$*"; }
die() { say "STOP: $*" >&2; exit 1; }
ask() { [ "${YES:-}" = 1 ] && return; read -r -p "$1 [y/N] " a </dev/tty || a=n; [[ "$a" == [yY]* ]] || die "nothing was started."; }
ready() { [ -f "$SYS/ready" ] || die "run this first: bash server.sh setup"; }
watching() { ! flock -n "$SYS/live.lock" true; }                     # live cameras need the graphics card for themselves
free_gpu() { ready; ! training || die "training is running. Wait for it, or run: bash server.sh stop"; ! watching || die "live cameras are running. Press Ctrl+C in their window first."; }
training() { [ -f "$PID" ] && ps -p "$(cat "$PID")" -o args= 2>/dev/null | grep -q pipeline.py; }

# Chooses the GPU with most free memory. Sets GPU and FREE (MB); FREE=0 without a usable GPU.
gpu() {
  FREE=0; local busy="" line
  command -v nvidia-smi >/dev/null && line="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu,name --format=csv,noheader,nounits 2>/dev/null |
    { if [ -n "${GPU:-}" ]; then awk -F', ' -v g="$GPU" '$1==g'; else sort -t, -k2 -nr; fi; } | sed -n 1p)" || line=""
  if [ -n "$line" ]; then IFS=, read -r GPU FREE busy name <<<"$line"; FREE="${FREE// /}"; busy="${busy// /}"; [[ "$FREE" =~ ^[0-9]+$ ]] || FREE=0; fi
  BUSY="$busy"
}
use_gpu() {
  gpu
  if [ "$FREE" = 0 ]; then ask "No NVIDIA GPU found. This will be extremely slow. Continue on the processor?"; export CUDA_VISIBLE_DEVICES=""; return; fi
  [ "$FREE" -ge "$1" ] || die "only $FREE MB of GPU memory is free and $1 MB is needed. Other software is using the GPU."
  say "Using GPU $GPU with $FREE MB free."
  if [[ "$BUSY" =~ ^[0-9]+$ ]] && [ "$BUSY" -gt 10 ]; then ask "That GPU is $BUSY% busy, perhaps with live cameras. This would slow them down. Continue?"; fi
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
}

check() {
  say "--- copy everything from here ---"
  say "System:    $( (. /etc/os-release && echo "$PRETTY_NAME") 2>/dev/null || uname -s), $(uname -m)"
  say "Processor: $(nproc) threads, $(awk '/MemTotal/{printf "%.0f GB", $2/1048576}' /proc/meminfo) memory"
  local place="$WORK"; while [ ! -e "$place" ]; do place="$(dirname "$place")"; done
  local free; free="$(df -Pk "$place" | awk 'NR==2{print int($4/1048576)}')"
  if [ -n "$WSL" ] && [ -d /mnt/c ]; then           # Ubuntu reports its own virtual size; drive C: is the real limit
    local c; c="$(df -Pk /mnt/c | awk 'NR==2{print int($4/1048576)}')"; [ "$c" -ge "$free" ] || free="$c"
  fi
  say "Free disk: $free GB"
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.free,memory.total,utilization.gpu,driver_version --format=csv,noheader | sed 's/^/GPU (number, name, free, total, busy, driver): /'
  else say "GPU:       no working NVIDIA GPU found"; fi
  local bad=0 t; for t in git curl; do command -v $t >/dev/null || { say "Missing:   $t (Ubuntu: sudo apt install $t)"; bad=1; }; done
  [ "$(uname -m)" = x86_64 ] || { say "Problem:   only x86_64 servers are supported"; bad=1; }
  [ "$free" -ge 20 ] || { say "Problem:   at least 20 GB of free disk is needed"; bad=1; }
  gpu; [ "$FREE" -ge 6000 ] || { say "Problem:   a GPU with at least 6000 MB of free memory is needed for training"; bad=1; }
  [ $bad = 0 ] && say "Result:    suitable" || say "Result:    not ready, see above"
  say "--- to here ---"
}

setup() {
  command -v git >/dev/null || die "git is missing (Ubuntu: sudo apt install git)"
  mkdir -p "$WORK/raw" "$WORK/reviewed" "$WORK/videos" "$WORK/tags" "$RUN" "$YOLO_CONFIG_DIR"; chmod 700 "$WORK"
  rm -f "$SYS/ready"
  if [ ! -x "$SYS/uv" ]; then
    say "1/3 Getting the installer"
    curl -fsSL https://github.com/astral-sh/uv/releases/latest/download/uv-installer.sh | env UV_INSTALL_DIR="$SYS" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 || die "download failed. Does this server have internet access?"
  fi
  say "2/3 Installing the AI software (several GB, 5-20 minutes)"
  "$SYS/uv" venv -q --clear --python 3.11 "$SYS/env"
  "$SYS/uv" pip install -q --python "$PY" -r "$HERE/../tools/requirements-export.txt" pillow-heif lap
  # Servers have no screen libraries; use the OpenCV build that does not need them.
  local v; v="$("$SYS/uv" pip show --python "$PY" opencv-python 2>/dev/null | awk '/^Version/{print $2}')"
  "$SYS/uv" pip uninstall -q --python "$PY" opencv-python opencv-python-headless 2>/dev/null || true
  "$SYS/uv" pip install -q --python "$PY" "opencv-python-headless==${v:-4.10.0.84}"
  say "3/3 Checking"
  gpu; [ "$FREE" = 0 ] || export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
  "$PY" - <<'P' || die "the check failed. Send me the lines above."
import cv2, torch
from ultralytics import settings
settings.update({"sync": False})           # no usage statistics to Ultralytics
if torch.cuda.is_available():
    x = torch.rand(256, 256, device=0)     # fails if this PyTorch is too old for the card
    assert (x @ x).sum().item() > 0
    print("GPU works:", torch.cuda.get_device_name(0))
else:
    print("! The AI software cannot use a GPU here. Send me this line and the output of: bash server.sh check")
P
  touch "$SYS/ready"
  cp "$HERE/review.html" "$HERE/lines.html" "$WORK/"
  [ -z "$WSL" ] || say "To open that folder in Windows: cd $WORK && explorer.exe ."
  say "Ready. Put photos and videos in $WORK/raw, one sub-folder per camera, then run: bash server.sh label"
}

label() {
  free_gpu
  [ -n "$(find "$WORK/raw" -type f -print -quit)" ] || die "there is nothing in $WORK/raw yet."
  cp "$HERE/review.html" "$WORK/"
  use_gpu 5000; cd "$RUN"
  "$PY" "$HERE/pipeline.py" prelabel "$WORK" $([ "${1:-}" != again ] || echo --again)
  say; say "Next: copy review.html and the to-review zip to your PC, correct the boxes, and put the reviewed zip in $WORK/reviewed"
}

train() {
  ready; ! training || die "training is already running. See: bash server.sh status"
  free_gpu; ls "$WORK"/reviewed/*.zip >/dev/null 2>&1 || die "there is no reviewed zip in $WORK/reviewed yet."
  use_gpu 5000; cd "$RUN"
  local batch="${BATCH:-}"
  [ -n "$batch" ] || { if [ "$FREE" -ge 11000 ]; then batch=16; elif [ "$FREE" -ge 7000 ]; then batch=8; else batch=4; fi; }
  # Detached, so it goes on when you close the connection; low priority, so live software goes first on the processor.
  nohup setsid nice -n 10 "$PY" "$HERE/pipeline.py" train "$WORK" --base "${MODEL:-yolo26s.pt}" --imgsz "${SIZE:-640}" --epochs "${EPOCHS:-100}" --batch "$batch" >"$LOG" 2>&1 </dev/null &
  echo $! >"$PID"; sleep 5
  training || { tail -5 "$LOG"; die "training did not start, see above."; }
  if [ -n "$WSL" ]; then say "Training has started. Keep this window open and the laptop plugged in and awake: closing it stops the training."
  else say "Training has started. You can close this window."; fi
  say "To see how far it is: bash server.sh status"
}

next() {
  free_gpu
  cp "$HERE/review.html" "$WORK/"
  use_gpu 5000; cd "$RUN"
  "$PY" "$HERE/pipeline.py" next "$WORK"
}

windows_folder() {   # Desktop or Downloads, wherever Windows keeps it, as a Linux path
  local p; p="$(powershell.exe -NoProfile -Command "[Console]::OutputEncoding=[Text.Encoding]::UTF8; (New-Object -ComObject Shell.Application).NameSpace('shell:$1').Self.Path" 2>/dev/null | tr -d '\r')" || return 0
  [ -z "$p" ] || wslpath -u "$p" 2>/dev/null || true
}

auto() {
  ready
  exec 9>"$SYS/auto.lock"; flock -n 9 || die "it is already running in another window."
  mkdir -p "$WORK/reviewed" "$WORK/tags" "$WORK/stock" "$WORK/orders" "$WORK/videos"; cp "$HERE/part_used.html" "$HERE/review.html" "$HERE/lines.html" "$WORK/"
  training || use_gpu 5000                      # asks its questions now, not in the middle of the night
  unset CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER
  export YES=1
  if [ -n "$WSL" ]; then "$PY" "$HERE/auto.py" "$WORK" "$(windows_folder Downloads)"; else "$PY" "$HERE/auto.py" "$WORK"; fi
}

review() {
  [ -n "$WSL" ] || die "this is only for Windows. Elsewhere: open $WORK/review.html in a browser."
  local z page; z="$(ls "$WORK"/batches/to-review-*.zip 2>/dev/null | tail -1)" || true
  [ -n "$z" ] || die "there are no labelled photos yet. Put photos in $WORK/raw first."
  cp "$HERE/review.html" "$WORK/"; page="$(wslpath -w "$WORK/review.html")"
  wslpath -w "$z" | tr -d '\r\n' | clip.exe || true
  explorer.exe "$page" || true                         # explorer reports an error even when it worked
  say "The review page opens in your browser. Press Open zip there, then Ctrl+V and Enter: the file's address is already copied."
  say "If no page opened, paste this in the address bar of Chrome:"; say "  $page"
  say "If Ctrl+V gives nothing, type this instead:"; say "  $(wslpath -w "$z")"
}

shortcut() {
  [ -n "$WSL" ] || die "this is only for Windows."
  local d; d="$(windows_folder Desktop)"; [ -d "$d" ] || die "the Windows desktop folder was not found."
  local repo; repo="$(cd "$HERE/.." && pwd)"
  printf '%s\r\n' '@echo off' 'title Depot training' \
    "wsl.exe -d ${WSL_DISTRO_NAME:-Ubuntu} -- bash -lc \"cd '$repo' && (git pull --ff-only || echo Continuing without the newest version); bash training/server.sh auto\"" 'pause' >"$d/Depot training.bat"
  say "Done. Double-click 'Depot training' on your desktop to start."
}

public() { [ "$(curl -s -o /dev/null -m 20 -w '%{http_code}' "https://api.github.com/repos/$1")" = 200 ]; }   # visible without signing in

# Two ways in. A key first; many office networks cut that connection, so otherwise a token over ordinary web traffic.
# Both are made for this one repository only, and stay in $SYS.
connect() {
  ready
  local repo="${1:-}" key="$SYS/results_key" new="$SYS/results.new" base="${DEPOT_GITHUB:-https://github.com}" out="" port host
  repo="${repo#https://github.com/}"; repo="${repo%/}"; repo="${repo%.git}"
  [[ "$repo" =~ ^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$ ]] || die "write it like this: bash server.sh connect yourname/depot-results"
  ! public "$repo" || die "$repo is public. Make a PRIVATE repository, because results are not for everyone."
  export GIT_TERMINAL_PROMPT=0
  if [ -f "$key" ]; then            # made by an earlier version of this command, and perhaps already added on GitHub
    # GitHub's own identity, from its official address, so the reports cannot go to an impostor.
    curl -fsS -m 30 https://api.github.com/meta | "$PY" -c 'import json,sys
for k in json.load(sys.stdin)["ssh_keys"]: print("[ssh.github.com]:443", k); print("github.com", k)' >"$SYS/github_host" || die "GitHub could not be reached. Try again in a few minutes."
    for port in 443 22; do
      host="$([ $port = 443 ] && echo ssh.github.com || echo github.com)"
      local ssh="ssh -i '$key' -o IdentitiesOnly=yes -o UserKnownHostsFile='$SYS/github_host' -o BatchMode=yes -o ConnectTimeout=10"
      rm -rf "$new"
      if out="$(GIT_SSH_COMMAND="$ssh" git clone -q -c core.sshCommand="$ssh" "ssh://git@$host:$port/$repo.git" "$new" 2>&1)"; then connected "$repo"; return; fi
    done
    say "The key did not work on this network, so here is the way that uses ordinary web traffic."; say
  fi
  say "1. Open  $base/settings/personal-access-tokens/new?name=depot-laptop&contents=write"
  say "2. Expiration: choose the longest you are comfortable with. The reports stop on that day."
  say "3. Repository access: 'Only select repositories', and choose ${repo#*/}."
  say "4. Permissions: 'Contents' must be there with 'Read and write'. Add it if it is not."
  say "5. Press Generate token and copy it. Treat it like a password: paste it only here."
  local token
  read -r -s -p "Paste the token here and press Enter (nothing will be shown): " token <"${DEPOT_TTY:-/dev/tty}"; say
  token="$(tr -d '[:space:]' <<<"$token")"
  [[ "$token" =~ ^(github_pat|ghp)_[A-Za-z0-9_]+$ ]] || die "that does not look like a token; it starts with github_pat_. Run this again."
  local file="$SYS/results_token"; rm -f "$file"
  (umask 077; printf '%s\n' "${base/:\/\//://x-access-token:$token@}" >"$file")
  rm -rf "$new"
  if ! out="$(git clone -q -c credential.helper= -c credential.helper="store --file='$file'" "$base/$repo.git" "$new" 2>&1)"; then
    rm -f "$file"; say "$out" | tail -2
    die "GitHub refused it. Check that the token is for ${repo#*/} and has Contents: Read and write, then run this again."
  fi
  connected "$repo"
}

connected() {   # the new copy works: put it in place and send a first report
  local new="$SYS/results.new"
  git -C "$new" config user.name depot-training; git -C "$new" config user.email depot-training@localhost
  git -C "$new" config depot.repo "$1"
  rm -rf "$SYS/results"; mv "$new" "$SYS/results"
  "$PY" "$HERE/auto.py" --report "$WORK" >/dev/null
  (send) || die "reading works but writing does not. Give the token 'Contents: Read and write' (or the key 'Allow write access'), then run this again."
  say "Connected. From now on every report is sent to https://github.com/$1 by itself. Photos are never sent."
}

send() {   # only report.txt
  local r="$SYS/results"; [ -d "$r/.git" ] || die "not connected. Run: bash server.sh connect yourname/depot-results"
  ! public "$(git -C "$r" config depot.repo)" || die "the results repository is public now. Nothing was sent."
  cp "$WORK/send-to-claude/report.txt" "$r/report.txt"; git -C "$r" add report.txt
  git -C "$r" diff --cached --quiet || git -C "$r" commit -qm "Report $(date '+%Y-%m-%d %H:%M')"
  GIT_TERMINAL_PROMPT=0 git -C "$r" push -q origin HEAD:refs/heads/main || die "the report could not be sent. It goes along with the next one."
  say "Report sent."
}

video() {
  free_gpu
  mkdir -p "$WORK/videos"; cp "$HERE/lines.html" "$WORK/"
  [ -n "$(find "$WORK/videos" -maxdepth 1 -type f -print -quit)" ] || die "put a video in $WORK/videos first."
  "$PY" -c "import lap" 2>/dev/null || "$SYS/uv" pip install -q --python "$PY" lap        # set up before this command existed
  use_gpu 4000; cd "$RUN"
  "$PY" "$HERE/video_test.py" "$WORK" "$@"
}

text_reader() {
  "$PY" -c "import rapidocr_onnxruntime" 2>/dev/null || { say "Installing the text reader (once, 20 MB)"
    "$SYS/uv" pip install -q --python "$PY" --no-deps rapidocr-onnxruntime==1.4.4          # its own OpenCV needs a screen
    "$SYS/uv" pip install -q --python "$PY" pyclipper shapely six pyyaml tqdm pillow; }
}

tags() {
  ready; mkdir -p "$WORK/tags"; text_reader
  "$PY" "$HERE/tag_reader.py" "$WORK" "$@"
}

excel_reader() { "$PY" -c "import openpyxl" 2>/dev/null || "$SYS/uv" pip install -q --python "$PY" openpyxl==3.1.5; }

stock() {
  ready; mkdir -p "$WORK/stock"; cp "$HERE/part_used.html" "$WORK/"; excel_reader
  "$PY" "$HERE/stock_check.py" "$WORK"
}

live() {
  free_gpu; excel_reader
  "$PY" -c "import lap" 2>/dev/null || "$SYS/uv" pip install -q --python "$PY" lap
  local set="$WORK/cameras/settings.txt" cams="$WORK/cameras/cameras.txt"
  if [ ! -f "$cams" ]; then "$PY" "$HERE/live.py" "$WORK" || true; [ -z "$WSL" ] || notepad.exe "$(wslpath -w "$cams")" & return; fi
  ! grep -qE '^ *plates *= *[^ ]' "$set" 2>/dev/null || text_reader
  exec 8>"$SYS/live.lock"; flock -n 8 || die "live cameras are already running in another window."
  use_gpu 3000; cd "$RUN"
  ! grep -qE '^ *second_look *= *[^ ]' "$set" 2>/dev/null || second_start
  local rc began
  while :; do
    began=$SECONDS; rc=0
    "$PY" "$HERE/live.py" "$WORK" || rc=$?
    [ $rc != 0 ] && [ $rc != 130 ] || break
    [ $((SECONDS - began)) -ge 60 ] || die "it could not start, see above."      # a wrong setting; trying again will not help
    say "It stopped unexpectedly. Starting again."; sleep 5
  done
}

OLLAMA="$SYS/ollama"; MIND="${DEPOT_MIND:-qwen3-vl:4b-instruct}"
second_stop() { [ ! -f "$SYS/ollama.pid" ] || { kill "$(cat "$SYS/ollama.pid")" 2>/dev/null || true; rm -f "$SYS/ollama.pid"; }; }   # frees the graphics memory
second_start() {   # only reachable from this computer
  trap second_stop EXIT
  curl -s -m 3 http://127.0.0.1:11434/api/version >/dev/null && return
  [ -x "$OLLAMA/bin/ollama" ] || die "second_look is on, but not installed. Run: bash server.sh second-look"
  OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS="$OLLAMA/models" OLLAMA_NUM_PARALLEL=1 OLLAMA_NO_CLOUD=1 nohup setsid "$OLLAMA/bin/ollama" serve >"$SYS/ollama.log" 2>&1 </dev/null 8>&- &
  echo $! >"$SYS/ollama.pid"
  local i; for i in $(seq 1 30); do curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null && return; sleep 1; done
  tail -5 "$SYS/ollama.log"; die "the second AI did not start, see above."
}

second_look() {
  ready
  if [ ! -x "$OLLAMA/bin/ollama" ]; then
    say "1/2 Downloading Ollama, the program that runs it (about 2 GB)"
    "$PY" -c "import zstandard" 2>/dev/null || "$SYS/uv" pip install -q --python "$PY" zstandard
    rm -rf "$OLLAMA.new"; mkdir -p "$OLLAMA.new"
    curl -fL --progress-bar https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst |
      "$PY" -c 'import sys, tarfile, zstandard
with zstandard.ZstdDecompressor().stream_reader(sys.stdin.buffer) as z, tarfile.open(fileobj=z, mode="r|") as t: t.extractall(sys.argv[1], filter="tar")' "$OLLAMA.new" || die "the download failed. Run this again."
    [ -x "$OLLAMA.new/bin/ollama" ] || die "the download is not what was expected."
    rm -rf "$OLLAMA"; mv "$OLLAMA.new" "$OLLAMA"
  fi
  second_start
  say "2/2 Downloading the model $MIND (about 3 GB)"
  OLLAMA_HOST=127.0.0.1:11434 "$OLLAMA/bin/ollama" pull "$MIND" || die "the model could not be downloaded. Run this again."
  say "Ready. To switch it on, put this in $WORK/cameras/settings.txt:  second_look = $MIND"
}

status() {
  if training; then
    say "Training is running."; tr '\r' '\n' <"$LOG" | grep -E '^ +[0-9]+/[0-9]+ ' | tail -1 | awk '{print "Round " $1 " (it may finish early once it stops improving)"}'
  elif [ -f "$LOG" ] && grep -q '^Saved to ' "$LOG"; then
    say "Training is finished."; local out; out="$(grep '^Saved to ' "$LOG" | tail -1 | cut -c10-)"; say; cat "$out/report.txt"; say; say "Files: $out"
  elif [ -f "$LOG" ]; then say "Training stopped without finishing. Last lines:"; tr '\r' '\n' <"$LOG" | tail -8
  else say "No training has been started yet."; fi
}

stop() { training || { say "No training is running."; return; }; ask "Stop the training? Its progress will be lost."; kill -- "-$(cat "$PID")"; say "Stopped."; }

[ "${1:-}" != second-look ] || set -- second_look
case "${1:-}" in check|setup|label|train|next|auto|shortcut|connect|send|review|video|tags|stock|live|second_look|status|stop) "$@" ;; *) sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;; esac
