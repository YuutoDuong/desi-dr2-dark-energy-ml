#!/bin/bash
# Stage 0: download the raw data listed in data/raw/README.md, pinned to tags and commits,
# and write data/raw/MANIFEST.tsv (path, bytes, sha256, url, time). Run:
#   bash scripts/00_download_data.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
MAN="$RAW/MANIFEST.tsv"

BAO=https://raw.githubusercontent.com/CobayaSampler/bao_data/v2.6
SN=https://raw.githubusercontent.com/CobayaSampler/sn_data/v1.8
DES=https://raw.githubusercontent.com/des-science/DES-SN5YR/c9a4fcafc4cbd19bd750dee47fc76194a45c181f

entries=()
# DESI DR2 BAO: all tracers combined, and each tracer on its own (8 x mean + cov)
for stem in ALL_GCcomb BGS_BRIGHT-21.35_GCcomb ELG_LOPnotqso_GCcomb_z1.1-1.6 "LRG+ELG_LOPnotqso_GCcomb" \
            LRG_GCcomb_z0.4-0.6 LRG_GCcomb_z0.6-0.8 Lya_GCcomb QSO_GCcomb; do
  for kind in mean cov; do
    f="desi_gaussian_bao_${stem}_${kind}.txt"
    entries+=("cobaya_packages/data/bao_data/desi_bao_dr2/$f|$BAO/desi_bao_dr2/${f//+/%2B}")
  done
done
# Supernovae, in the layout Cobaya's installer creates (sn_data v1.8)
for f in README.md \
         PantheonPlus/Pantheon+SH0ES.dat PantheonPlus/Pantheon+SH0ES_STAT+SYS.cov PantheonPlus/config.dataset \
         DESY5/DES-SN5YR_HD.csv DESY5/covsys_000.txt DESY5/config.dataset \
         DES-Dovekie/DES-Dovekie_HD.csv DES-Dovekie/covtot_inv_000.npz DES-Dovekie/config.dataset \
         Union3/full_long.dataset Union3/lcparam_full.txt Union3/mag_covmat.txt; do
  entries+=("cobaya_packages/data/sn_data/$f|$SN/${f//+/%2B}")
done
# DES comparison products (read only, never executed)
for f in 5_COSMOLOGY/README.md \
         5_COSMOLOGY/chains/flcdm/bao_lcdm_nautilus.txt 5_COSMOLOGY/chains/flcdm/dovekie_bao_lcdm_nautilus.txt \
         5_COSMOLOGY/chains/w0wacdm/bao_w0wacdm_nautilus.txt 5_COSMOLOGY/chains/w0wacdm/dovekie_bao_w0wacdm_nautilus.txt \
         4_DISTANCES_COVMAT/DES-Dovekie_HD.csv 4_DISTANCES_COVMAT/DES-Dovekie-SN_Likelihood.py; do
  entries+=("des_sn5yr/$f|$DES/$f")
done

printf 'path\tbytes\tsha256\turl\tdownloaded_utc\n' > "$MAN"
total=0
for e in "${entries[@]}"; do
  rel="${e%%|*}"; url="${e#*|}"
  out="$RAW/$rel"
  mkdir -p "$(dirname "$out")"
  curl -fsSL --retry 3 --retry-delay 5 -o "$out.part" "$url"
  mv "$out.part" "$out"
  bytes=$(stat -c %s "$out"); sha=$(sha256sum "$out" | cut -d' ' -f1)
  printf '%s\t%s\t%s\t%s\t%s\n' "$rel" "$bytes" "$sha" "$url" "$(date -u +%FT%TZ)" >> "$MAN"
  total=$((total + bytes))
  printf '%11d  %s\n' "$bytes" "$rel"
done
echo "files: ${#entries[@]}  total bytes: $total"
