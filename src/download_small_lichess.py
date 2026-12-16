"""
Download a SMALL Lichess dataset: stream one monthly file, keep the first N
clean rated blitz games, write them to a local .pgn, then stop the download.

Only the beginning of the monthly file is downloaded -- the connection is
closed as soon as N games have been kept.

Install once:   pip install zstandard
Run:            python download_small_lichess.py --month 2016-01 --games 150000
Output:         lichess_blitz_2016-01_150000.pgn  (plain PGN, readable by python-chess)
"""
import argparse
import io
import re
import time
import urllib.request
from collections import Counter

URL_TEMPLATE = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
HEADER_RE = re.compile(r'^\[(\w+) "(.*)"\]\s*$')
VALID_RESULTS = {"1-0", "0-1", "1/2-1/2"}
VALID_TERMINATIONS = {"Normal", "Time forfeit"}   # drops "Abandoned", "Rules infraction"


def iter_games(text_stream):
    """Yield (headers_dict, raw_game_text) for each game in a PGN text stream."""
    lines = []
    for line in text_stream:
        if line.startswith("[Event ") and lines:
            yield _finish(lines)
            lines = []
        lines.append(line)
    if lines:
        yield _finish(lines)


def _finish(lines):
    headers = {}
    for line in lines:
        m = HEADER_RE.match(line)
        if m:
            headers[m.group(1)] = m.group(2)
    return headers, "".join(lines).rstrip("\n") + "\n\n"


def passes_filters(h, seen_ids):
    if "Blitz" not in h.get("Event", ""):
        return False
    if h.get("Result") not in VALID_RESULTS:
        return False
    if not (h.get("WhiteElo", "").isdigit() and h.get("BlackElo", "").isdigit()):
        return False
    if h.get("Termination") not in VALID_TERMINATIONS:
        return False
    game_id = h.get("Site", "")
    if not game_id or game_id in seen_ids:
        return False
    seen_ids.add(game_id)
    return True


def extract_games(text_stream, out_file, max_games):
    """Keep the first max_games games that pass the filters. Returns stats."""
    seen_ids, results = set(), Counter()
    scanned = kept = 0
    for headers, raw in iter_games(text_stream):
        scanned += 1
        if passes_filters(headers, seen_ids):
            out_file.write(raw)
            results[headers["Result"]] += 1
            kept += 1
            if kept >= max_games:
                break
        if scanned % 50_000 == 0:
            print(f"  scanned {scanned:,} games, kept {kept:,}")
    return scanned, kept, results


def open_lichess_stream(month):
    import zstandard  # imported here so the parsing code can be tested without it
    url = URL_TEMPLATE.format(month=month)
    response = urllib.request.urlopen(url)
    reader = zstandard.ZstdDecompressor().stream_reader(response)
    return response, io.TextIOWrapper(reader, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", default="2016-01", help="YYYY-MM (use 2016 or later)")
    ap.add_argument("--games", type=int, default=150_000, help="number of games to keep")
    ap.add_argument("--out", default=None, help="output .pgn path")
    args = ap.parse_args()
    out_path = args.out or f"lichess_blitz_{args.month}_{args.games}.pgn"

    print(f"Streaming {URL_TEMPLATE.format(month=args.month)}")
    start = time.time()
    response, text = open_lichess_stream(args.month)
    try:
        with open(out_path, "w", encoding="utf-8") as out:
            scanned, kept, results = extract_games(text, out, args.games)
    finally:
        response.close()   # stops the download here

    print(f"\nDone in {time.time() - start:.0f} s -> {out_path}")
    print(f"Scanned {scanned:,} games, kept {kept:,}")
    print(f"White wins (1-0):   {results['1-0']:,}")
    print(f"Black wins (0-1):   {results['0-1']:,}")
    print(f"Draws (1/2-1/2):    {results['1/2-1/2']:,}")
    if kept < args.games:
        print("Note: reached end of file before collecting the requested number of games.")


if __name__ == "__main__":
    main()