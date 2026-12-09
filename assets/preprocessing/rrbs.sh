#!/usr/bin/env bash
# rrbs.sh -- single-end RRBS: FASTQ -> strand-merged, 0-based Bismark CpG coverage
#
# The steps and parameters are those used for the ENCODE RRBS samples in the ARUNA paper:
#   trim_galore --rrbs
#   bismark --se
#   bismark_methylation_extractor --single-end
#   coverage2cytosine --merge_CpG --zero_based
# RRBS reads must NOT be deduplicated, so there is no deduplicate_bismark step.
#
# Output (input for `aruna impute`):
#   <out_dir>/<stem>_trimmed_bismark_bt2.bismark.cpgMerged.CpG_report.merged_CpG_evidence.cov
#
# Usage:
#   rrbs.sh -i reads.fastq.gz -g /path/to/bismark_hg38 -o out/SAMPLE [--cores 8] [--keep-intermediates]

set -euo pipefail

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }

CORES=8
KEEP=0
FQ="" GENOME="" OUT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -i|--input) FQ="$2"; shift 2;;
        -g|--genome) GENOME="$2"; shift 2;;
        -o|--out-dir) OUT="$2"; shift 2;;
        --cores) CORES="$2"; shift 2;;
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
FINAL="$OUT/${S}_trimmed_bismark_bt2.bismark.cpgMerged.CpG_report.merged_CpG_evidence.cov"

trim_galore --fastqc --gzip --cores "$CORES" --rrbs "$FQ" --output_dir "$OUT/"

bismark --genome "$GENOME" --se "$OUT/${S}_trimmed.fq.gz" --fastq --parallel "$CORES" --gzip --output_dir "$OUT/"

bismark_methylation_extractor --single-end --output "$OUT/" --gzip --multicore "$CORES" \
    --bedGraph --zero_based "$OUT/${S}_trimmed_bismark_bt2.bam"

coverage2cytosine --merge_CpG --zero_based --genome_folder "$GENOME" \
    -o "$OUT/${S}_trimmed_bismark_bt2.bismark.cpgMerged" \
    "$OUT/${S}_trimmed_bismark_bt2.bismark.cov.gz"

if [[ "$KEEP" -eq 0 ]]; then
    rm -f "$OUT/${S}_trimmed.fq.gz" "$OUT/${S}_trimmed_bismark_bt2.bam" "$OUT"/*_trimmed_bismark_bt2.txt.gz
fi

[[ -s "$FINAL" ]] || { echo "Expected output not found: $FINAL" >&2; exit 1; }
echo "Done: $FINAL"
