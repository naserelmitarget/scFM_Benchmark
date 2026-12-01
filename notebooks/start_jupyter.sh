#!/bin/bash
# JupyterLab for the scFM project on the NPU server (port 8890). From your laptop: ssh -N -L 8890:127.0.0.1:8890 <server>
source /home/NASER/scFM/scfm_env.sh
cd /home/NASER/scFM
jupyter lab --no-browser --ip=127.0.0.1 --port=8890 --allow-root --notebook-dir=/home/NASER/scFM
