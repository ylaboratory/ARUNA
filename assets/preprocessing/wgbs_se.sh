#!/usr/bin/env bash
# wgbs_se.sh -- single-end WGBS: FASTQ -> strand-merged, 0-based Bismark CpG coverage
#
# The steps and parameters are those used for the ARUNA paper. They match
# wgbs_pe.sh except for the single-end changes: no --paired, bismark --se,
# deduplicate_bismark -s, and the extractor runs with --single-end (without the
# paired-end-only --no_overlap / --ignore_r2). Reads are deduplicated (WGBS).
#
# Output (input for `aruna impute`):
#   <out_dir>/<stem>_trimmed_bismark_bt2.deduplicated.bismark.cpgMerged.CpG_report.merged_CpG_evidence.cov
#
# Usage:
#   wgbs_se.sh -i reads.fastq.gz -g /path/to/bismark_hg38 -o out/SAMPLE \
#              [--trim-cores 8] [--bismark-cores 12] [--keep-intermediates]

set -euo pipefail

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }

TRIM_CORES=8
BISMARK_CORES=12
KEEP=0
FQ="" GENOME="" OUT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -i|--input) FQ="$2"; shift 2;;
        -g|--genome) GENOME="$2"; shift 2;;
        -o|--out-dir) OUT="$2"; shift 2;;
        --trim-cores) TRIM_CORES="$2"; shift 2;;
        --bismark-cores) BISMARK_CORES="$2"; shift 2;;
        --keep-intermediates) KEEP=1; shift;;
        -h|--help) usage; exit 0;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1;;
    esac
done
[[ -n "$FQ" && -n "$GENOME" && -n "$OUT" ]] || { usage >&2; exit 1; }
[[ -f "$FQ" ]] || { echo "FASTQ not found: $FQ" >&2; exit 1; }
[[ -d "$GENOME/Bisulfite_Genome" ]] || { echo "Not a Bismark genome folder (run bismark_genome_preparation): $GENOME" >&2; exit 1; }

S=$(basename "$FQ"); S=${S%.gz}; S=${S%.fastq}; S=${S%.fq}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
FINAL="$OUT/${S}_trimmed_bismark_bt2.deduplicated.bismark.cpgMerged.CpG_report.merged_CpG_evidence.cov"

trim_galore --cores "$TRIM_CORES" --gzip "$FQ" --output_dir "$OUT"

bismark --genome "$GENOME" -q --parallel "$BISMARK_CORES" --gzip --se \
    "$OUT/${S}_trimmed.fq.gz" --output_dir "$OUT"

deduplicate_bismark --bam -s --output_dir "$OUT" "$OUT/${S}_trimmed_bismark_bt2.bam"

bismark_methylation_extractor --single-end --output "$OUT" --gzip \
    --multicore "$BISMARK_CORES" --bedGraph --zero_based \
    "$OUT/${S}_trimmed_bismark_bt2.deduplicated.bam"

coverage2cytosine --merge_CpG --zero_based --genome_folder "$GENOME" \
    -o "${S}_trimmed_bismark_bt2.deduplicated.bismark.cpgMerged" \
    --dir "$OUT" "$OUT/${S}_trimmed_bismark_bt2.deduplicated.bismark.cov.gz"

if [[ "$KEEP" -eq 0 ]]; then
    rm -f "$OUT/${S}_trimmed.fq.gz" "$OUT"/*.bam "$OUT"/*_trimmed_bismark_bt2*.txt.gz
fi

[[ -s "$FINAL" ]] || { echo "Expected output not found: $FINAL" >&2; exit 1; }
echo "Done: $FINAL"
