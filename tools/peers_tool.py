"""Helper for the daily peer review (his ask, 9 Dec 2026). Used by Claude's scheduled task, not by the nightly run.

  python tools/peers_tool.py lines --market in [--run RUN_ID] [--out DIR]
      Finds the latest successful run that built the market (or RUN_ID), and writes from its log:
        DIR/peer_lines_<market>.txt   the PEER| lines (today's Big Gainers, or more with peers_days)
        DIR/theme_pub.pem             the public key the sealed files must be sealed for
  python tools/peers_tool.py seal --market in --plain peers_in.json --pub DIR/theme_pub.pem
      Seals the plain master copy into data/peers_<market>.sealed.json (opened only by the nightly run's key).
  python tools/peers_tool.py check --market in --plain peers_in.json
      Checks the plain file: unknown group ids in "near", symbols in two groups, empty groups.

The plain master copy lives in his claude.ai project (claude/champion-scan/peers-<market>.json), never in the repo.
"""
import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "Afzal577/champion-scan"


def sh(*a):
    return subprocess.run(a, check=True, capture_output=True, text=True).stdout


def find_run(market):
    runs = json.loads(sh("gh", "run", "list", "-R", REPO, "-w", "update.yml", "-L", "15", "--json",
                         "databaseId,conclusion,displayTitle,status"))
    for r in runs:
        if r["status"] != "completed" or r["conclusion"] != "success":
            continue
        log = sh("gh", "run", "view", str(r["databaseId"]), "-R", REPO, "--log")
        if f"Peers {market}:" in log:
            return r["databaseId"], log
    sys.exit(f"No finished run with peers for {market} in the last 15 runs")


def lines(a):
    if a.run:
        rid, log = a.run, sh("gh", "run", "view", str(a.run), "-R", REPO, "--log")
    else:
        rid, log = find_run(a.market)
    os.makedirs(a.out, exist_ok=True)
    body = [re.sub(r"^.*?Z (?=PEER\|)", "", ln) for ln in log.splitlines() if "PEER|" in ln]
    # the run prints one market's lines; with market=both keep the block after "Peers <market>:"
    if f"Peers {a.market}:" in log and "Peers " in log:
        blk, on = [], False
        for ln in log.splitlines():
            if f"Peers {a.market}:" in ln:
                on = True
            elif re.search(r"Peers review (in|us|tw):", ln):
                if on:
                    break
            elif on and "PEER|" in ln:
                blk.append(re.sub(r"^.*?Z (?=PEER\|)", "", ln))
        body = blk or body
    open(os.path.join(a.out, f"peer_lines_{a.market}.txt"), "w").write("\n".join(body) + "\n")
    m = re.search(r"-----BEGIN PUBLIC KEY-----(.*?)-----END PUBLIC KEY-----", log, re.S)
    key = "".join(x.split()[-1] for x in m.group(1).splitlines()
                  if x.strip() and re.fullmatch(r"[A-Za-z0-9+/=]+", x.split()[-1]) and not x.strip().endswith("Z"))
    pem = "-----BEGIN PUBLIC KEY-----\n" + "\n".join(key[i:i + 64] for i in range(0, len(key), 64)) + "\n-----END PUBLIC KEY-----\n"
    open(os.path.join(a.out, "theme_pub.pem"), "w").write(pem)
    print(f"run {rid}: {len(body)} PEER lines -> {a.out}/peer_lines_{a.market}.txt")


def seal(a):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    obj = json.load(open(a.plain))
    pub = serialization.load_pem_public_key(open(a.pub, "rb").read())
    der = pub.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    aes, iv = os.urandom(32), os.urandom(12)
    data = AESGCM(aes).encrypt(iv, gzip.compress(json.dumps(obj, separators=(",", ":")).encode()), None)
    k = pub.encrypt(aes, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    out = {"fp": hashlib.sha256(der).hexdigest()[:16], "k": base64.b64encode(k).decode(),
           "iv": base64.b64encode(iv).decode(), "data": base64.b64encode(data).decode()}
    path = os.path.join(ROOT, "data", f"peers_{a.market}.sealed.json")
    json.dump(out, open(path, "w"))
    print(f"sealed {len(obj.get('groups', []))} groups -> {path}")


def check(a):
    obj = json.load(open(a.plain))
    ids = [g["id"] for g in obj["groups"]]
    dup = {i for i in ids if ids.count(i) > 1}
    where = {}
    for g in obj["groups"]:
        for s in g["m"]:
            where.setdefault(s, []).append(g["id"])
    bad_near = [(g["id"], n) for g in obj["groups"] for n in g.get("near", []) if n not in ids]
    print(f"{len(ids)} groups, {len(where)} stocks; duplicate ids: {sorted(dup) or 'none'}")
    print(f"near ids that don't exist: {bad_near or 'none'}")
    print(f"small groups (<2): {[g['id'] for g in obj['groups'] if len(g['m']) < 2] or 'none'}")
    multi = {s: g for s, g in where.items() if len(g) > 1}
    print(f"stocks in 2+ groups ({len(multi)}): " + " ".join(s + "=" + "+".join(g) for s, g in list(multi.items())[:40]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lines", "seal", "check"])
    ap.add_argument("--market", required=True, choices=["in", "us", "tw"])
    ap.add_argument("--run")
    ap.add_argument("--out", default="/tmp/peers")
    ap.add_argument("--plain")
    ap.add_argument("--pub")
    a = ap.parse_args()
    {"lines": lines, "seal": seal, "check": check}[a.cmd](a)
