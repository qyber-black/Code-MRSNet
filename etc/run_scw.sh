#!/usr/bin/env bash
#
# run_scw.sh - MRSNet - run jobs on SCW
#
# SPDX-License-Identifier: AGPL-3.0-or-later
# SPDX-FileCopyrightText: Copyright (C) 2021-2022 Frank C Langbein <frank@langbein.org>, Cardiff University

default_host="hawklogin.cf.ac.uk"

cmd=""
user=""
host=$default_host
job_mem="32G"
job_gpus="2"
job_time="1-00:00:00"

if [ ! -x ./mrsnet.py ]; then
  echo "$0: must be run from root of mrsnet source directory" >&2
  exit 1
fi

while [ -n "$1" ]; do
  if [ "$1" = "--host" ] || [ "$1" = "--mem" ] || [ "$1" = "--gpus" ] || [ "$1" = "--time" ]; then
    if [ "$#" -lt 2 ] || [ -z "$2" ] || [[ "$2" == --* ]]; then
      echo "$0: $1 requires a value" >&2
      exit 2
    fi
    case "$1" in
      --host) host=$2 ;;
      --mem) job_mem=$2 ;;
      --gpus) job_gpus=$2 ;;
      --time) job_time=$2 ;;
    esac
    shift 2
  elif [ "$1" = "-h" -o "$1" = "--help" ]; then
    cat <<EOD
$0 [-h|--help] [--host HOST] [--mem MEM] [--gpus N] [--time LIMIT] USER [sync DATASET_PATH |
                                   run MODEL_PATH ARGS |
                                   check MODEL_PATH]

Schedule MRSNet job on SCW.

  COMMAND:
    sync            synchronise MRSNet code and given dataset
    run             start MRSNet job
    check           check if MRSNet job is done

  USER              SCW user id
  HOST              SCW scheduling host
  DATASET_PATH      Dataset path, relative to current directory
  MODEL_PATH        Model path, relative to current directory
  ARGS              MRSNet arguments

  OPTIONS:
    -h, --help      This help text
    --host          SCW login host [$default_host]
    --mem           Job memory [32G]
    --gpus          GPU count [2]
    --time          Slurm time limit [1-00:00:00]

Former 128G profile: --mem 128G --gpus 1 --time 2-00:00:00
Place resource options before USER and the command.
EOD
    exit 0
  else
    if [ -z "$user" ]; then
      user="$1"
      shift
    elif [ -z "$cmd" ]; then
      cmd="$1"
      shift
      if [ "$cmd" = run -o "$cmd" = check ]; then
        MODEL_PATH="$1"
        shift
        ARGS="$*"
        break
      elif [ "$cmd" = "sync" ]; then
        DATASET_PATH="$1"
        break
      else
        echo "$0: unknown command $cmd" >&2
        exit 1
      fi
    else
      echo "$0: extra argument: $1" >&2
      exit 1
    fi
  fi
done

if [[ ! "$job_mem" =~ ^[0-9]+[KMGTP]?$ ]] || [[ ! "$job_gpus" =~ ^[1-9][0-9]*$ ]] || [[ ! "$job_time" =~ ^[0-9]+(-[0-9]+)?(:[0-9]{1,2}){0,2}$ ]]; then
  echo "$0: invalid --mem, --gpus or --time value" >&2
  exit 2
fi

if [ -z "$user" ]; then
  echo "$0: no user specified" >&2
  exit 1
fi
if [ -z "$cmd" ]; then
  echo "$0: no command specified" >&2
  exit 1
fi

if [ "$cmd" == sync ]; then

  echo "# Sync'ing code from `pwd`"
  rsync -a --delete --append-verify --progress --exclude='.git' --exclude '.idea' --exclude='__pycache__' --exclude 'data' --exclude 'venv' --exclude 'mrsnet/simulators' . ${user}@${host}:code-mrsnet
  ssh ${user}@${host} 'find code-mrsnet/data/jobs-scw -type d -empty -delete 2>/dev/null 1>&2'

  echo "# Sync'ing dataset $DATASET_PATH"
  ssh ${user}@${host} 'mkdir -p 'code-mrsnet/$DATASET_PATH
  rsync -a --delete --append-verify --progress $DATASET_PATH/ ${user}@${host}:code-mrsnet/$DATASET_PATH

elif [ "$cmd" == run ]; then

  echo "# Schedule job for $MODEL_PATH"
  folder="code-mrsnet/data/jobs-scw/$MODEL_PATH"

  cat <<EOF | ssh ${user}@${host} 'mkdir -p "'$folder'" && cat - >"'$folder'/job.sh"'
#!/bin/bash --login
#SBATCH --job-name=${MODEL_PATH}
#SBATCH --output=${folder}/out.log
#SBATCH --error=${folder}/err.log
#SBATCH -p gpu_v100,gpu
#SBARCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=${job_mem}
#SBATCH --gres=gpu:${job_gpus}
#SBATCH --time=${job_time}

module purge
module load system/auto
module load hpcw
module load python/3.9.2
module load CUDA/11.5

export LD_LIBRARY_PATH=~/.local/cuda/lib:~/.local/lib:\$LD_LIBRARY_PATH

cd ~/code-mrsnet

echo "Job ${MODEL_PATH}:"
echo "  \$SLURM_JOB_NAME/\$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

/usr/bin/env python3 ./mrsnet.py train --verbose $ARGS

test "\$?" = 0 && date >~/${folder}/done
EOF

  ssh ${user}@${host} 'sbatch -A `grep '^MRSNet ' ~/projects  | cut -d\  -f2` '$folder/job.sh

else

  echo "# Check $MODEL_PATH"
  folder="code-mrsnet/data/jobs-scw/$MODEL_PATH"

  ssh ${user}@${host} 'ls '$folder 2>/dev/null 1>&2
  if [ "$?" != 0 ]; then
    echo "OFFLINE"
  else
    ssh ${user}@${host} 'ls '$folder/done 2>/dev/null 1>&2
    if [ "$?" != 0 ]; then
      n="`ssh ${user}@${host} squeue -n $MODEL_PATH 2>/dev/null | sed -n '1!p'`"
      if [ -z "$n" ]; then
        # Delete job folder and model
        ssh ${user}@${host} rm -rf $folder code-mrsnet/$MODEL_PATH
        echo "FAILED"
      else
        ssh ${user}@${host} tail -2 $folder/out.log
        echo "WAIT"
      fi
    else
      # Copy results
      echo "Done: $MODEL_PATH"
      mkdir -p $MODEL_PATH
      src="`echo $MODEL_PATH | sed -e 's,^.*/data/model/,,'`"
      rsync -a --delete --append-verify --progress ${user}@${host}:code-mrsnet/data/model/$src/ $MODEL_PATH
      # Delete job folder and model
      ssh ${user}@${host} rm -rf $folder code-mrsnet/$MODEL_PATH
      echo "DONE"
    fi
  fi

fi
