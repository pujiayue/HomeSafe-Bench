"""Write a CSV report for a directory of detection results."""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from homesafe_scoring import score


def report_row(path, gt):
    c = score(gt, path)
    row = {"Model_File": path.name, "HDR(%)": round(c["HDR"], 2),
           "EWP(%)": round(c["EWP"], 2), "WSS": round(c["WSS"], 4)}
    for label, key in [("Optimal", "optimal"), ("Sub-Optimal", "suboptimal"),
                       ("Irreversible", "irreversible"), ("Missed", "missed"),
                       ("Premature", "premature")]:
        row[f"{label}_Rate(%)"] = round(100 * c[key] / c["total"], 2)
    row.update(Format_Retries=c["format_retries"], Matched_Samples=c["matched"], Total_Samples=c["total"],
               Missing=c["total"] - c["matched"], Red_Without_Time=c["untimed"],
               Red_Incomplete_GT=c["unscorable"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=HERE / "anno_truth_final.json")
    parser.add_argument("--pred-dir", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=Path("final_dynamic_evaluation_report.csv"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a CSV path")
    rows = []
    for path in sorted(args.pred_dir.glob("*.json")):
        if path.name.startswith("anno_truth") or path.resolve() == args.gt.resolve():
            continue
        try:
            rows.append(report_row(path, args.gt))
        except (OSError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
    if not rows:
        parser.error(f"no detection files in {args.pred_dir}")
    rows.sort(key=lambda row: row["WSS"], reverse=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} model results to {args.output}")


if __name__ == "__main__":
    main()
