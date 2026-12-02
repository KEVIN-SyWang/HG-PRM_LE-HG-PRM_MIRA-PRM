"""Validate the delivered experiment data and plotting bundle."""
from pathlib import Path
import argparse
import hashlib
import json
from xml.etree import ElementTree
import zlib

ROOT = Path(__file__).resolve().parent


def _validate_png(payload, name):
    if not payload.startswith(b'\x89PNG\r\n\x1a\n'):
        raise AssertionError(f'{name}: invalid PNG signature')
    offset = 8
    found_iend = False
    while offset + 12 <= len(payload):
        length = int.from_bytes(payload[offset:offset + 4], 'big')
        end = offset + length + 12
        if end > len(payload):
            raise AssertionError(f'{name}: truncated PNG chunk')
        chunk_type = payload[offset + 4:offset + 8]
        chunk_data = payload[offset + 8:offset + 8 + length]
        expected_crc = int.from_bytes(payload[offset + 8 + length:end], 'big')
        actual_crc = zlib.crc32(chunk_type)
        actual_crc = zlib.crc32(chunk_data, actual_crc) & 0xffffffff
        if actual_crc != expected_crc:
            raise AssertionError(f'{name}: invalid PNG checksum')
        offset = end
        if chunk_type == b'IEND':
            found_iend = True
            break
    if not found_iend:
        raise AssertionError(f'{name}: missing PNG end marker')


def _validate_figure(path):
    payload = path.read_bytes()
    if not payload:
        raise AssertionError(f'{path}: empty figure file')
    if path.suffix == '.png':
        _validate_png(payload, path)
    elif path.suffix == '.pdf':
        if not payload.startswith(b'%PDF-') or b'%%EOF' not in payload[-1024:]:
            raise AssertionError(f'{path}: incomplete PDF file')
    elif path.suffix == '.svg':
        try:
            ElementTree.fromstring(payload)
        except ElementTree.ParseError as exc:
            raise AssertionError(f'{path}: invalid SVG file') from exc

def validate(mode="paper", check_original=False):
    if mode != "paper":
        raise ValueError("This validator checks the delivered paper-profile data; use smoke_test.py for code checks.")
    import pandas as pd

    from confirmation_contract import preflight
    from resume_paper_mode_from_exp5 import PAPER_ROW_COUNTS

    hashes=json.loads((ROOT/"provenance/raw_checksums.json").read_text())
    for name, expected in (hashes.items() if check_original else []):
        actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        assert actual==expected, f"Original evidence changed: {name}"
    counts={}
    validated_figures = 0
    for exp, expected in PAPER_ROW_COUNTS.items():
        df=pd.read_csv(ROOT/"results"/exp/"raw.csv",low_memory=False)
        assert len(df)==expected, (exp,len(df),expected)
        assert set(df["mode"])=={"paper"}, exp
        counts[exp]=len(df)
        out=ROOT/"results/comparison_exports"/exp
        assert (out/"summary.csv").is_file() and (out/"raincloud_long.csv").is_file(),exp
        for extension in ("png", "pdf", "svg"):
            figures = list(out.glob(f"*.{extension}"))
            assert len(figures) >= 4, (exp, extension, len(figures))
            for figure in figures:
                _validate_figure(figure)
                validated_figures += 1
    raw=pd.read_csv(ROOT/"results/exp9_confirmation/confirmation/raw.csv")
    checked, integrity=preflight(raw)
    assert len(checked)==864
    pairs=pd.read_csv(ROOT/"results/exp9_confirmation/confirmation/analysis_map_mission/pairwise_mission_effects.csv")
    assert len(pairs)==144 and set(pairs.groupby("baseline").size())=={48}
    assert not pairs.duplicated(["baseline","map_hash","mission_id","mission_seed","route_hash"]).any()
    for stem in ("Fig3_holdout_dumbbell","Fig4_holdout_raincloud"):
        for ext in ("png","pdf","svg"):
            figure = ROOT/"results/comparison_exports/paper_plot_data"/(stem+"."+ext)
            assert figure.is_file()
            _validate_figure(figure)
            validated_figures += 1
    report={"development_rows":sum(counts.values()),"experiment_rows":counts,"frozen_rows":len(raw),"raw_checksums_unchanged":True if check_original else None,"paired_mission_rows":len(pairs),"validated_comparison_figures":validated_figures}
    (ROOT/"results/validation_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",default="paper",choices=["paper","quick"])
    p.add_argument("--check-original",action="store_true")
    p.add_argument("--r12-archive", type=Path, help="verify the frozen R3.1 archive used by the R12 figures")
    args=p.parse_args()
    if args.r12_archive is None:
        validate(args.mode,args.check_original)
    else:
        from jksuci_r12_figures.workflow import verify_archive

        if args.check_original or args.mode != "paper":
            p.error("--r12-archive is a separate validation and does not use --check-original or --mode quick")
        try:
            sha256 = verify_archive(args.r12_archive)
        except (OSError, ValueError) as exc:
            p.exit(1, f"{exc}\n")
        print(json.dumps({"r12_archive_verified": True, "sha256": sha256}))
