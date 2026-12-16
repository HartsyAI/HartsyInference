import sys

from report.totals import load_rows, totals_by_category


def main(argv):
    with open(argv[0], encoding="utf-8") as handle:
        rows = load_rows(handle.readlines())
    for category, total in sorted(totals_by_category(rows).items()):
        print(f"{category}: {total:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
