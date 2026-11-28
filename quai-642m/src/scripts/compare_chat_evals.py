"""Compare equal-budget reports, refusing mismatched evaluation conditions."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trainer.chat_evaluation import compare_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--max-accuracy-drop', type=float, default=0.)
    args = parser.parse_args()
    if not 0 <= args.max_accuracy_drop <= 1:
        parser.error('max-accuracy-drop must be within [0,1]')
    baseline = json.loads(Path(args.baseline).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    report = compare_reports(baseline, candidate, args.max_accuracy_drop)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
