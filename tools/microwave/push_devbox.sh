#!/bin/bash
# WS -> devbox: plugin code + plans
H=${1:-mm-dev8}; D=/mnt/training/robot_learning/users/yelin/sim/codes/lobby_mw_plugin
rsync -a --exclude .git ~/codes/create_bmk_wt/lobby_mw_plugin/ $H:$D/
rsync -a --include="/bmkgen/***" --exclude="*" ~/codes/create_bmk_wt/lobby_mw/ $H:$(dirname $D)/lobby_mw_bmkgen/
