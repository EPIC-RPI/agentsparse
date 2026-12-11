#!/usr/bin/env bash
# Start kernel-arm workers of the confirmation run on this host: one per GPU given.
#   launch.sh "GPU GPU ..." LENGTHS        e.g. launch.sh "0 2 3" 16384,8192,4096
cd "${LC_DIR:?LC_DIR: the run directory on the GPU host (items/, out/, code/, data/)}" || exit 1
for g in $1; do
  log=logs/k_$(hostname -s)_g$g.log
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$PWD/code/tmi nohup ../env/bin/python code/lc/run_k.py run \
    --items items --out out/k --lengths "$2" --steal-dead --tensors data/tensors_l1b.npz \
    >> "$log" 2>&1 < /dev/null &
  echo -e "$(date -Is)\t$(hostname -s)\tgpu$g\tpid $!\trun_k lengths $2\tcode $(head -c 7 code/COMMIT)\tlog $log" >> launched.tsv
done
