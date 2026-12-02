"""serve_gemma.start_tunnel retries when a quick tunnel registers no URL (V15 failure, 2026-12-02)."""
import importlib.util, os, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sg", os.path.join(HERE, "..", "kaggle", "serve_gemma.py"))
sg = importlib.util.module_from_spec(spec); spec.loader.exec_module(sg)
T = tempfile.mkdtemp(); sg.WORK = T
cnt = os.path.join(T, "cnt"); open(cnt, "w").write("0")
cf = os.path.join(T, "cloudflared")
open(cf, "w").write(f"""#!/bin/sh
n=$(cat {cnt}); n=$((n+1)); echo $n > {cnt}
if [ $n -lt 3 ]; then echo "ERR failed to request quick Tunnel: 429 https://api.trycloudflare.com/tunnel"; exit 1; fi
echo "INF |  https://abc-def.trycloudflare.com  |"; sleep 30
""")
os.chmod(cf, 0o755)
_s = time.sleep; sg.time.sleep = lambda s: None if s > 1 else _s(s)
logs = []; sg.log = lambda *a: logs.append(" ".join(map(str, a)))
p, url = sg.start_tunnel(tries=5)
assert url == "https://abc-def.trycloudflare.com", url
assert open(cnt).read().strip() == "3"
assert any("try 3" in l for l in logs), logs
assert not any("trycloudflare.com" in l for l in logs), logs
p.kill()
open(cnt, "w").write("-100")
p, url = sg.start_tunnel(tries=2)
assert url is None and p is None
time.sleep = _s
print("test_tunnel_retry: pass")
