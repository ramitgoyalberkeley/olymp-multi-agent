import argparse, requests, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    r = requests.get(args.url, timeout=60)
    r.raise_for_status()
    with open(args.out, "wb") as f:
        f.write(r.content)
    print(f"Saved {args.out} ({len(r.content)} bytes)")

if __name__ == "__main__":
    main()
