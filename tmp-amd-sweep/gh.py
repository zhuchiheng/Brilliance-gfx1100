"""GitHub API helper for AMD Qwen4 sweep. Usage:
  python gh.py search "q=qwen4+35b&sort=updated&per_page=50" out.json
  python gh.py readme owner/repo out.md
  python gh.py repo owner/repo out.json
"""
import json, sys, subprocess, os, time, urllib.request

def token():
    p = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("password="):
            return line[9:]
    return ""

TOK = token()

def gh(url, raw=False):
    req = urllib.request.Request(url, headers={
        "User-Agent": "kimi-code-agent",
        "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json",
        "Authorization": "Bearer " + TOK,
    })
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:200]
            if e.code == 403 and "rate limit" in body.lower():
                time.sleep(30); continue
            print(f"HTTP {e.code} {url}: {body}", file=sys.stderr)
            return None
        except Exception as e:
            print(f"ERR {url}: {e}", file=sys.stderr)
            time.sleep(5)
    return None

def main():
    cmd = sys.argv[1]
    if cmd == "search":
        q, out = sys.argv[2], sys.argv[3]
        txt = gh(f"https://api.github.com/search/repositories?{q}")
        if txt:
            open(out, "w", encoding="utf-8").write(txt)
            j = json.loads(txt)
            print(f"{q} -> total={j.get('total_count')} items={len(j.get('items', []))}")
            for it in j.get("items", []):
                print(f"  {it['full_name']} | star={it['stargazers_count']} | pushed={it['pushed_at'][:10]} | fork={it['fork']} | {(it.get('description') or '')[:110]}")
    elif cmd == "readme":
        repo, out = sys.argv[2], sys.argv[3]
        txt = gh(f"https://api.github.com/repos/{repo}/readme", raw=True)
        if txt:
            open(out, "w", encoding="utf-8").write(txt)
            print(f"{repo} readme -> {out} ({len(txt)} chars)")
        else:
            print(f"{repo} readme FAILED")
    elif cmd == "repo":
        repo, out = sys.argv[2], sys.argv[3]
        txt = gh(f"https://api.github.com/repos/{repo}")
        if txt:
            open(out, "w", encoding="utf-8").write(txt)
            j = json.loads(txt)
            print(f"{repo} | star={j['stargazers_count']} | pushed={j['pushed_at'][:10]} | {(j.get('description') or '')[:120]}")

main()
