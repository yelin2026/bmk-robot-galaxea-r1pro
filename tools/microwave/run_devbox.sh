#!/bin/bash
# run.sh <plan.json> <out> <gpu> [extra args] - on the sim host
export SIM=/mnt/training/robot_learning/users/yelin/sim; cd $SIM/lobby_mw; P=$1; O=$2; G=$3; shift 3
export ASSETS=/geniesim_assets BMKGEN_CODE=$SIM/codes/lobby_mw_bmkgen
timeout 900 $SIM/bin/geniesim-host-env.sh python3 $SIM/codes/lobby_mw_plugin/tools/microwave/mw_sim.py --plan $P --out $O --gpu $G --eval-code $SIM/codes/evaluate_sim_bmk_main "$@" > $O.log 2>&1
