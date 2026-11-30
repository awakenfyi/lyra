"""Create anonymized review sheets or join completed sheets by stable case id."""
import argparse
import json
import random
from pathlib import Path


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def write(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def index(rows):
    by_id = {row["id"]:row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError("Duplicate case id")
    return by_id


def packet(source, seed):
    index(source)
    rng = random.Random(seed)
    ordered = source.copy()
    rng.shuffle(ordered)
    sheet, key = [], []
    for n, p in enumerate(ordered):
        flip = rng.randrange(2)
        left, right = ("b","a") if flip else ("a","b")
        alias = f"case-{n+1:04d}"
        sheet.append(dict(id=alias, prefix=p["prefix"], first=p[left], second=p[right],
                          reply=p["reply"], choice=""))
        key.append(dict(id=alias, original=p["id"], first=left, second=right))
    return sheet, key


def join(source, reviews):
    cases = index(source)
    votes = {k:[] for k in cases}
    people = set()
    for name, sheet, key in reviews:
        if not name or name in people:
            raise ValueError("Each review needs a distinct rater")
        people.add(name)
        mapping, answers = index(key), index(sheet)
        if (set(mapping) != set(answers) or len(mapping) != len(cases)
                or {m["original"] for m in key} != set(cases)):
            raise ValueError("Incomplete review sheet or key")
        for alias, m in mapping.items():
            p = cases[m["original"]]
            row = answers[alias]
            if (name == p["author"] or not p["author"] or {m["first"],m["second"]} != {"a","b"}
                    or any(row[k] != p[k] for k in ("prefix","reply"))
                    or any(row[k] != p[m[k]] for k in ("first","second"))):
                raise ValueError("Author conflict or review contents differ from source")
            val = row["choice"]
            if val not in ("first","second","undecidable","equivalent"):
                raise ValueError("Invalid or missing choice")
            votes[p["id"]].append({"rater":name,"warranted":m.get(val,val)})
    if len(people) < 2 or any(p.get("fixture") for p in source):
        raise ValueError("Need two independent reviews of non-fixture items")
    return [dict(p, blind=True, votes=votes[p["id"]]) for p in source]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command",required=True)
    pack = sub.add_parser("packet")
    pack.add_argument("source",type=Path)
    pack.add_argument("sheet",type=Path)
    pack.add_argument("key",type=Path)
    pack.add_argument("--seed",type=int,required=True)
    collate = sub.add_parser("join")
    collate.add_argument("source",type=Path)
    collate.add_argument("output",type=Path)
    collate.add_argument("--review",nargs=3,action="append",required=True,metavar=("RATER","SHEET","KEY"))
    args = cli.parse_args()
    source = read(args.source)
    if args.command == "packet":
        if args.sheet.resolve() == args.key.resolve() or args.key.exists() or args.sheet.exists():
            cli.error("Supply two distinct new output paths")
        sheet, key = packet(source,args.seed)
        write(args.key,key)
        write(args.sheet,sheet)
    else:
        reviews = [(r,read(Path(s)),read(Path(k))) for r,s,k in args.review]
        write(args.output,join(source,reviews))


if __name__ == "__main__":
    main()
