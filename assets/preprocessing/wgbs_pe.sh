#!/usr/bin/env bash
# wgbs_pe.sh -- paired-end WGBS: FASTQ -> strand-merged, 0-based Bismark CpG coverage
#
# The steps and parameters are those used for the ARUNA paper:
#   trim_galore --paired
#   bismark -1/-2
#   deduplicate_bismark -p
#   bismark_methylation_extractor --paired-end --no_overlap --ignore_r2 2
#   coverage2cytosine --merge_CpG --zero_based
#
# Output (input for `aruna impute`):
#   <out_dir>/<R1 stem>_val_1_bismark_bt2_pe.deduplicated.bismark.cpgMerged.CpG_report.merged_CpG_evidence.cov
#
# Usage:
#   wgbs_pe.sh -1 R1.fastq.gz -2 R2.fastq.gz -g /path/to/bismark_hg38 -o out/SAMPLE \
#              [--trim-cores 8] [--bismark-cores 12] [--keep-intermediates]

set -euo pipefail

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }

TRIM_CORES=8
BISMARK_CORES=12
KEEP=0
R1="" R2="" GENOME="" OUT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -1) R1="$2"; shift 2;;
        -2) R2="$2"; shift 2;;
        -g|--genome) GENOME="$2"; shift 2;;
        -o|--out-dir) OUT="$2"; shift 2;;
        --trim-cores) TRIM_CORES="$2"; shift 2;;
        --bismark-cores) BISMARK_CORES="$2"; shift 2;;
        --keep-intermediates) KEEP=1; shift;;
        -h|--help) usage; exit 0;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1;;
    esac
done
[[ -n "$R1" && -n "$R2" && -n "$GENOME" && -n "$OUT" ]] || { usage >&2; exit 1; }
[[ -f "$R1" ]] || { echo "R1 not found: $R1" >&2; exit 1; }
[[ -f "$R2" ]] || { echo "R2 not found: $R2" >&2; exit 1; }
[[ -d "$GENOME/Bisulfite_Genome" ]] || { echo "Not a Bismark genome folder (run bismark_genome_preparation): $GENOME" >&2; exit 1; }

stem() { local f; f=$(basename "$1"); f=${f%.gz}; f=${f%.fastq}; f=${f%.fq}; echo "$f"; }
S1=$(stem "$R1"); S2=$(stem "$R2")
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
FINAL="$OUT/${S1}_val_1_bismark_bt2_pe.deduplicated.bismark.cpgMerged.CpG_report.merged_CpG_evidence.cov"

trim_galore --cores "$TRIM_CORES" --gzip --paired "$R1" "$R2" --output_dir "$OUT"

bismark --genome "$GENOME" -q --parallel "$BISMARK_CORES" --gzip \
    -1 "$OUT/${S1}_val_1.fq.gz" -2 "$OUT/${S2}_val_2.fq.gz" --output_dir "$OUT"

deduplicate_bismark --bam -p --output_dir "$OUT" "$OUT/${S1}_val_1_bismark_bt2_pe.bam"

bismark_methylation_extractor --paired-end --no_overlap --ignore_r2 2 --output "$OUT" --gzip \
    --multicore "$BISMARK_CORES" --bedGraph --zero_based \
    "$OUT/${S1}_val_1_bismark_bt2_pe.deduplicated.bam"

coverage2cytosine --merge_CpG --zero_based --genome_folder "$GENOME" \
    -o "${S1}_val_1_bismark_bt2_pe.deduplicated.bismark.cpgMerged" \
    --dir "$OUT" "$OUT/${S1}_val_1_bismark_bt2_pe.deduplicated.bismark.cov.gz"

if [[ "$KEEP" -eq 0 ]]; then
    rm -f "$OUT/${S1}_val_1.fq.gz" "$OUT/${S2}_val_2.fq.gz" "$OUT"/*.bam "$OUT"/*_bismark_bt2_pe*.txt.gz
fi

[[ -s "$FINAL" ]] || { echo "Expected output not found: $FINAL" >&2; exit 1; }
echo "Done: $FINAL"
