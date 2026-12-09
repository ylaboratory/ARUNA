"""
Command-line interface.

    aruna impute -i s1.cov s2.cov ... -o out/      # impute a cohort
    aruna impute --input-list samples.tsv -o out/
    aruna download                                 # fetch pretrained models + reference
"""

import argparse
import logging
import sys

from aruna import __version__


def _impute(args):
    from aruna.bundle import resolve_bundle
    from aruna.io import read_input_list, sample_name_from_path
    from aruna.pipeline import run_cohort

    samples = [(sample_name_from_path(p), p) for p in (args.input or [])]
    if args.input_list:
        samples += read_input_list(args.input_list)
    if not samples:
        sys.exit("error: give input files with -i and/or --input-list")

    bundle = resolve_bundle(args.model_dir, download=not args.no_download)
    run_cohort(
        samples, args.output_dir, bundle,
        panel=args.reference_panel,
        chromosomes=args.chromosomes,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        threads=args.threads,
        compress=not args.no_compress,
        tmp_dir=args.tmp_dir,
    )


def _download(args):
    from aruna.bundle import DEFAULT_BUNDLE, cache_root, download_bundle, Bundle

    dest = download_bundle(args.dest or cache_root() / DEFAULT_BUNDLE, on_demand=args.panel)
    Bundle(dest).verify()
    print(dest)


def build_parser():
    p = argparse.ArgumentParser(prog="aruna", description="ARUNA: upscale sparse DNA methylomes to whole-genome resolution.")
    p.add_argument("--version", action="version", version=f"aruna {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    imp = sub.add_parser(
        "impute",
        help="Impute a cohort of Bismark CpG coverage files.",
        description=(
            "Impute every hg38 CpG on chr1-chr22 for each input sample. Inputs are "
            "Bismark merged-CpG coverage files (coverage2cytosine --merge_CpG --zero_based). "
            "Slices are built from the cohort; with fewer than 8 samples they are completed "
            "with the reference panel shipped with the models (ENCODE RRBS). "
            "Measured CpGs keep their measured value in the output."
        ),
    )
    imp.add_argument("-i", "--input", nargs="+", metavar="COV",
                     help="Coverage files; sample name = file name up to the first '_'.")
    imp.add_argument("--input-list", metavar="TSV",
                     help="Sample sheet: one 'path' or 'name<TAB>path' per line.")
    imp.add_argument("-o", "--output-dir", required=True,
                     help="Writes <sample>.aruna.bedGraph.gz per sample.")
    imp.add_argument("--reference-panel", nargs="+", metavar="COV",
                     help="Use these coverage files instead of the bundled reference panel to complete "
                          "slices when the cohort has fewer than 8 samples (support only; no output).")
    imp.add_argument("--model-dir", help="Local bundle directory (default: download to $ARUNA_HOME).")
    imp.add_argument("--chromosomes", nargs="+", metavar="CHR", help="Subset of chr1-chr22 (default: all).")
    imp.add_argument("--device", default="auto",
                     help="auto (first GPU, else CPU; default), cpu, cuda:1, a list such as "
                          "cuda:0,cuda:1, or 'all' for every visible GPU. With several GPUs, "
                          "chromosomes are split across them; results are identical.")
    imp.add_argument("--threads", type=int, default=None,
                     help="CPU threads for reading/writing files and, on CPU, inference "
                          "(default: min(8, #cores)).")
    imp.add_argument("--tmp-dir", help="Scratch location (default: the output dir); needs ~0.4 GB per sample.")
    imp.add_argument("--batch-size", type=int, default=1024,
                     help="Patches per forward pass (default 1024); lower it if GPU memory is short.")
    imp.add_argument("--seed", type=int, default=0, help="Seed for slice sampling (default 0).")
    imp.add_argument("--no-download", action="store_true", help="Fail instead of downloading the bundle.")
    imp.add_argument("--no-compress", action="store_true", help="Write plain .bedGraph instead of .bedGraph.gz.")
    imp.set_defaults(func=_impute)

    dl = sub.add_parser("download", help="Download the pretrained models and hg38 CpG reference (~320 MB).")
    dl.add_argument("--dest", help="Target directory (default: $ARUNA_HOME/<bundle>).")
    dl.add_argument("--panel", action="store_true",
                    help="Also download the ENCODE reference panel (121 MB), needed only for cohorts "
                         "smaller than 8; otherwise it is fetched automatically when first needed.")
    dl.set_defaults(func=_download)
    return p


def main(argv=None):
    logging.basicConfig(format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
