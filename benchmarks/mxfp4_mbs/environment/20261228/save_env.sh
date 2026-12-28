#!/bin/bash
# Text snapshot of the software and hardware the MBS/AMS experiments ran on, for reproducing them
# without a container image; committed to the vLLM branch next to the code it describes. Writes:
#   git.txt, worktree.diff  vLLM worktree: commit, remotes, uncommitted changes; sha256 and CMake build
#                           settings of the compiled extensions imported from it
#   python.txt              interpreter; versions and import paths as the experiments see them
#                           (PYTHONPATH=<worktree>); torch build configuration; origin and hash of every
#                           wheel installed from a file; git commit of every package installed from a
#                           source directory
#   pip_freeze.txt          pip freeze
#   collect_env.txt         vLLM's environment report (python -m vllm.collect_env, ROCR 0 only)
#   dpkg.txt                every Debian package with its version, ROCm included
#   gpu.txt                 ROCm and HIP configuration; amd-smi version (driver), list and topology;
#                           static info, firmware and current metrics of our GPU
#   amd_smi_static.txt      amd-smi static of every GPU; rocminfo.txt: full rocminfo
#   system.txt              OS, host kernel command line and memory settings, CPU, memory, container,
#                           file systems
#   env_container.txt       environment of the container (PID 1); env_shell.txt: toolchain variables
#                           the launching shell adds on top
#   serving.txt             protocol, environment, quantization configurations, server and client
#                           commands of the online benchmarks (run_bench_serve.sh); distinct vLLM
#                           "non-default args" of their server logs
#   models.txt              model files and sha256 (HASH_WEIGHTS=1: of the weights too, compared with the
#                           HF repo named by the last two path components); HF revisions of the models
#                           loaded by repo id, from the server logs
#   factors.sha256          AMS factor files, relative to the experiment directory
#   save_env.sh             this script
# Serial numbers and UUIDs are masked; variables named like credentials are left out, token-like
# values masked.
# Usage: [HASH_WEIGHTS=1] bash save_env.sh [output dir, default <worktree>/benchmarks/mxfp4_mbs/environment/<date>]
set -uo pipefail
D=${MBS_AMS_DIR:-/home/haoyanli/a121_quark/mbs_ams}
W=${VLLM_DIR:-/home/haoyanli/a121_quark/nho2_mbs_row}
GPU=3  # amd-smi index of ROCR 0
HUB=/root/.cache/huggingface/hub
MODELS=${MODELS:-/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B Qwen/Qwen3.5-35B-A3B}
SERVE_LOGS=${SERVE_LOGS:-bench_serve bench_serve_1k1k bench_serve_8k1k_w1 bench_serve_pgf2 bench_serve_8k1k_pg128}
O=${1:-$W/benchmarks/mxfp4_mbs/environment/$(date +%Y%m%d)}
mkdir -p $O
O=$(cd $O && pwd)
h() { echo; echo "## $*"; }
mask() {
  sed -E -e 's/((SERIAL|Serial|serial|UUID|Uuid|uuid)[A-Za-z_]*[[:space:]]*[:=][[:space:]]*)[^[:space:],]+/\1<masked>/g' \
    -e 's/(hf_|ghp_|gho_|github_pat_|sk-)[A-Za-z0-9_-]{16,}/\1<masked>/g' -e 's/[[:space:]]+$//'
}
secret='^([^=]*_)?(KEY|TOKEN|SECRET|PASS|PASSWD|PASSWORD|CREDENTIALS?|AUTH|API)(_[^=]*)?='
# the snapshots themselves are not part of the worktree state
ex=()
case $O in $W/*) ex=(":(exclude)$(dirname ${O#$W/})") ;; esac

{
  echo "vLLM worktree $W"
  git -C $W log -1 --format='commit %H%ndate %ad%nsubject %s' --date=iso
  echo "branch $(git -C $W branch --show-current)"
  h remotes; git -C $W remote -v | sed -E 's#//[^/@]+@#//#'
  h "remote-tracking branches holding the commit"; git -C $W branch -r --contains HEAD
  h history; git -C $W log --oneline -5
  h "uncommitted changes (diff in worktree.diff)"; git -C $W status --porcelain -- . "${ex[@]}"
  h "compiled extensions imported from the worktree"
  (cd $W && ls -l --time-style=full-iso vllm/*.so && sha256sum vllm/*.so)
  h "their CMake build settings ($W/build/rocm)"
  grep -E '^(CMAKE_BUILD_TYPE|CMAKE_GENERATOR|CMAKE_[A-Z]+_COMPILER|CMAKE_HIP_FLAGS_RELEASE|CMAKE_HIP_PLATFORM|GPU_TARGETS|VLLM_TARGET_DEVICE|VLLM_PYTHON_EXECUTABLE|Torch_DIR|ROCM_PATH)[:=]' \
    $W/build/rocm/CMakeCache.txt
  grep -h -E 'set\(CMAKE_HIP_COMPILER(_ID|_VERSION)? ' $W/build/rocm/CMakeFiles/*/CMakeHIPCompiler.cmake
  h "vllm/_version.py"; grep -E '^__version__|^__commit_id__' $W/vllm/_version.py
} 2>&1 | mask > $O/git.txt
git -C $W diff HEAD -- . "${ex[@]}" > $O/worktree.diff
[ -s $O/worktree.diff ] || rm -f $O/worktree.diff

{
  python3 -VV; echo "python3 $(command -v python3), vllm $(command -v vllm)"
  h "imports as in the experiments (PYTHONPATH=$W)"
  ROCR_VISIBLE_DEVICES=0 PYTHONPATH=$W python3 - <<'EOF' 2>&1 | grep -v -E '^(INFO|WARNING|DEBUG)|^\['
import importlib
for m in ("vllm", "torch", "triton", "aiter"):
    x = importlib.import_module(m)
    print(m, getattr(x, "__version__", "-"), x.__file__)
import torch
print("torch.version.hip", torch.version.hip, "| torch git", torch.version.git_version)
print("\n## torch build configuration")
print(torch.__config__.show())
EOF
  h "packages installed from files (name, version, url, wheel hash)"
  python3 - <<'EOF'
import importlib.metadata as md, json
for d in sorted(md.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
    u = d.read_text("direct_url.json")
    if u:
        u = json.loads(u)
        print(d.metadata["Name"], d.version, u.get("url", ""), u.get("archive_info", {}).get("hash", ""))
EOF
  h "packages installed from source directories (git commit, uncommitted files)"
  python3 - <<'EOF' |
import importlib.metadata as md, json
for d in md.distributions():
    u = d.read_text("direct_url.json")
    if u and "dir_info" in json.loads(u):
        print(d.metadata["Name"], json.loads(u)["url"].removeprefix("file://"))
EOF
  while read -r n p; do
    echo "$n $p: $(git -C $p log -1 --format='%H %ad' --date=short 2>/dev/null || echo 'not a git checkout'),"\
      "$(git -C $p status --porcelain 2>/dev/null | wc -l) uncommitted"
  done
} 2>&1 | mask > $O/python.txt
python3 -m pip freeze > $O/pip_freeze.txt 2>&1
{
  echo "# \"vLLM Build Flags\" below come from environment variables at snapshot time; the extensions"\
       "were built for ROCm gfx950, see git.txt"
  ROCR_VISIBLE_DEVICES=0 PYTHONPATH=$W timeout 600 python3 -m vllm.collect_env
} 2>&1 | mask > $O/collect_env.txt
dpkg-query -W -f='${Package}\t${Version}\t${Architecture}\n' 2>&1 | sort > $O/dpkg.txt

{
  echo "ROCm $(cat /opt/rocm/.info/version) ($(readlink -f /opt/rocm))"
  h "hipconfig --full"; hipconfig --full
  h "amd-smi version (driver)"; timeout 120 amd-smi version
  h "amd-smi list"; timeout 120 amd-smi list
  h "amd-smi topology"; timeout 120 amd-smi topology
  h "amd-smi static, GPU $GPU (ROCR 0)"; timeout 120 amd-smi static -g $GPU
  h "amd-smi firmware, GPU $GPU"; timeout 120 amd-smi firmware -g $GPU
  h "amd-smi metric, GPU $GPU, at snapshot time"; timeout 120 amd-smi metric -g $GPU
} 2>&1 | mask > $O/gpu.txt
timeout 300 amd-smi static 2>&1 | mask > $O/amd_smi_static.txt
timeout 300 rocminfo 2>&1 | mask > $O/rocminfo.txt

{
  uname -a
  h os-release; cat /etc/os-release
  h "host kernel command line"; cat /proc/cmdline
  h "memory and NUMA settings"
  for f in /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag \
           /proc/sys/kernel/numa_balancing; do
    echo "$f: $(cat $f 2>/dev/null)"
  done
  h cpu; lscpu
  h memory; free -g; grep -E '^(MemTotal|HugePages_Total|Hugepagesize)' /proc/meminfo
  h container
  echo "PID 1: $(tr '\0' ' ' < /proc/1/cmdline)"
  [ -e /.dockerenv ] && echo "docker container, /.dockerenv from $(stat -c %y /.dockerenv)"
  echo "hostname $(hostname)"
  h "file systems of the code, the experiment data and the models"; df -h $W $D /mnt/dcgpuval $HUB
} 2>&1 | mask > $O/system.txt

tr '\0' '\n' < /proc/1/environ | grep -v -i -E "$secret" | sort | mask > $O/env_container.txt
{
  echo "# toolchain variables of the launching shell beyond the container environment" \
       "(the experiments' own variables are in serving.txt)"
  v=$(env | grep -E '^(VLLM|ROCM|ROCR|HIP|HSA|AITER|TRITON|PYTORCH|TORCH|HF_|TRANSFORMERS|TOKENIZERS|OMP|NCCL|RCCL|MIOPEN|PYTHON|LD_|CUDA|MBS_|SAFETENSORS)' |
      grep -v -i -E "$secret" | grep -v -x -F -f $O/env_container.txt | sort)
  echo "${v:-(none)}"
} | mask > $O/env_shell.txt

S=$D/scripts/run_bench_serve.sh
{
  echo "# online benchmarks: $S"
  sed -n '2,/^set /p' $S | grep '^#'
  h "environment and quantization configurations"
  grep -E '^(PORT|Q8|Q35|QWEN[0-9A-Z_]*|SERVER_ENV|CLIENT_ENV)=' $S
  h "server, client and the runs of one configuration"
  sed -n '/^serve()/,/^}/p; /^bench()/,/^}/p; /^one()/,/^}/p' $S
  h "per-configuration and per-model settings"; sed -n '/case \$c in/,/esac/p; /case \$model in/,/esac/p' $S
  for d in $SERVE_LOGS; do
    h "logs/$d: distinct vLLM non-default args (one server log each)"
    for f in $D/logs/$d/*server.log; do
      grep -m1 -o "non-default args: .*" $f | sed "s#^#$(basename $f) #"
    done | sort -k2 -u
  done
} 2>&1 | mask > $O/serving.txt

{
  for m in $MODELS; do
    h "$m"
    if [ -d "$m" ]; then
      ls -l --time-style=full-iso $m
      (cd $m && sha256sum *.json)
      if [ "${HASH_WEIGHTS:-0}" = 1 ]; then
        sums=$(cd $m && ls *.safetensors | xargs -P 8 -n 1 sha256sum | sort -k2)
        echo "$sums"
        repo=$(basename $(dirname $m))/$(basename $m)
        sha=$(timeout 30 curl -s https://huggingface.co/api/models/$repo |
              python3 -c "import json, sys; print(json.load(sys.stdin).get('sha', ''))" 2>/dev/null)
        oids=$(timeout 30 curl -s https://huggingface.co/api/models/$repo/tree/main | python3 -c "
import json, sys
for f in json.load(sys.stdin):
    if f.get('lfs'):
        print(f['lfs']['oid'])" 2>/dev/null)
        if [ -n "$oids" ]; then
          same=$(comm -12 <(awk '{print $1}' <<< "$sums" | sort) <(sort <<< "$oids") | wc -l)
          echo "HF $repo main (revision $sha): $same of $(wc -l <<< "$sums") weight files identical"
        else
          echo "HF $repo: not reachable, weights not compared"
        fi
      fi
    else
      c=$HUB/models--${m//\//--}
      [ -d $c/snapshots ] && echo "HF cache revisions: $(ls $c/snapshots | tr '\n' ' ')" || echo "not in the HF cache"
      echo "revisions in the server logs (count, path):"
      grep -rhoE "models--${m//\//--}/snapshots/[0-9a-f]{40}" $D/logs 2>/dev/null | sort | uniq -c
    fi
  done
} > $O/models.txt 2>&1

(cd $D && find factors -type f | sort | xargs -P 8 -n 64 sha256sum | sort -k2) > $O/factors.sha256
cp "$(readlink -f "${BASH_SOURCE[0]}")" $O/save_env.sh 2> /dev/null
echo "environment written to $O"
