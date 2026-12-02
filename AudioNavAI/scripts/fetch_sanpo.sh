#!/usr/bin/env bash
set -euo pipefail
# Official dataset is ~6 TB. Download only the exact session / subset path requested.
if [[ $# -ne 2 ]]; then echo "Usage: $0 REMOTE_PATH_UNDER_v0 LOCAL_DIRECTORY"; exit 2; fi
if [[ -z "$1" || "$1" == '/' || "$1" == '.' ]]; then echo 'Select a subset; full bucket download disabled.'; exit 2; fi
mkdir -p "$2"
gcloud storage cp -r "gs://gresearch/sanpo_dataset/v0/$1" "$2"
