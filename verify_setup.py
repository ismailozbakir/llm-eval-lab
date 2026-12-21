"""agent_outputs/verify_setup.py — AGENTS.md kurallarina uygun kurulum dogrulama.

Calistirma (PROJE KOKUNDEN, yalnizca .venv-sandbox python ile — Kural 1):
    .venv-sandbox\Scripts\python.exe agent_outputs\verify_setup.py

Bu script:
  * Mevcut hicbir proje dosyasini degistirmez/oltremez/silmez (Kural 2 — salt-okur).
  * Yalnizca agent_outputs/ icine rapor + tmp probe yazar (Kural 3).
  * Rapor: agent_outputs/verify_report_<tarih>.txt
"""
from __future__ import annotations

import datetime
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))   # <proje>/agent_outputs
ROOT = os.path.dirname(HERE)                        # proje koku

# --- Referans hash'ler (sha256, ilk 12 hex) -------------------------------
# patched5/core — bu turun teslimi (6 dosya duzenlendi, 2 dosya orijinalle ayni)
PATCHED5 = {
    "judge.py":       "c170550a2dc4",
    "hardware.py":    "904e5cfd0962",
    "installer.py":   "99db5192f455",
    "metrics.py":     "883508a6d58f",
    "suites.py":      "aeb79119e89e",
    "telemetry.py":   "3bdc193f849b",
    "data_engine.py": "886b366f110a",   # orijinalle birebir ayni
    "exceptions.py":  "44f323985280",   # orijinalle birebir ayni
}
# Orijinal yuklemelerin hash'i (patched5'ten farkli olanlar icin ayirt edici)
ORIJINAL = {
    "judge.py":     "6dc2cc318b16",
    "hardware.py":  "7497cd935052",
    "installer.py": "658cc637a451",
    "metrics.py":   "da584b069512",
    "suites.py":    "ebd417b843e2",
    "telemetry.py": "9345f161442d",
}
# patched4 — onceki turun app/runner/pages teslimi
PATCHED4 = {
    "app.py":                   "359f2311c179",
    os.path.join("core", "runner.py"):  "5376cdd6dceb",
    os.path.join("pages", "1_Arena.py"): "aa1a6d360c15",
    os.path.join("pages", "2_Eval_Lab.py"): "cbe7f753686b",
}
ORIJINAL_APP = {
    "app.py": "a026bf19cedf",
    os.path.join("core", "runner.py"): "ab32c735cec5",
}
# test_core_real.py'nin ihtiyaci olan paketler
LAZIM_MODLAR = ("polars", "pandas", "rouge_score", "nltk", "six", "absl", "openai", "torch")
BILGI_MODLAR = ("streamlit", "datasets", "transformers")

_lines: list[str] = []

def p(s: str = "") -> None:
    print(s)
    _lines.append(s)

def sha12(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]

ok = True

p("=== AGENTS.md KURULUM DOGRULAMA ===")
p(f"Tarih       : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
p(f"Python      : {sys.version.split()[0]}")
p(f"Interpreter : {sys.executable}")
p(f"Proje koku  : {ROOT}")

# --- Kural 1: yalnizca .venv-sandbox pythonu -----------------------------
norm = sys.executable.replace("/", os.sep)
kural1 = (os.sep + ".venv-sandbox" + os.sep + "Scripts" + os.sep) in norm
p()
p(f"[Kural 1] .venv-sandbox interpretermi      : {'OK' if kural1 else 'FAIL — .venv-sandbox disi python kostu!'}")
ok &= kural1

# --- Paketler --------------------------------------------------------------
p()
p("[Paketler] test_core_real.py icin gerekenler")
for m in LAZIM_MODLAR:
    try:
        mod = __import__(m)
        p(f"  OK    {m:12s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        ok = False
        p(f"  FAIL  {m:12s} {type(e).__name__}: {e}")
p("[Paketler] bilgi amacli (test icin sart degil)")
for m in BILGI_MODLAR:
    try:
        mod = __import__(m)
        p(f"  OK    {m:12s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        p(f"  --    {m:12s} {type(e).__name__} (yok — test icin sart degil)")

# --- core/ surum haritasi (salt-okur) --------------------------------------
p()
p("[core/ dosya surum haritasi]")
core_dir = os.path.join(ROOT, "core")
patched_adet = 0
for fn in sorted(PATCHED5):
    fp = os.path.join(core_dir, fn)
    if not os.path.isfile(fp):
        ok = False
        p(f"  {fn:18s} BULUNAMADI")
        continue
    hsh = sha12(fp)
    if hsh == PATCHED5[fn]:
        etik = "PATCHED5 ✓"
        patched_adet += 1
    elif hsh == ORIJINAL.get(fn):
        etik = "ORIJINAL — patch henuz kopyalanmamis"
    else:
        etik = "FARKLI — ne patched5 ne orijinal (ellerle degistirilmis?)"
        ok = False
    p(f"  {fn:18s} {hsh}  {etik}")
p(f"  --> patched5 durumu: {patched_adet}/6 duzenlenen dosya" + (" (2 dosya zaten aynidi)" if patched_adet == 6 else ""))

# --- app/runner/pages haritasi (bilgi) --------------------------------------
p()
p("[app/runner/pages] (bilgi — patched4 kopyalandi mi?)")
for rel, ph in PATCHED4.items():
    fp = os.path.join(ROOT, rel)
    if not os.path.isfile(fp):
        p(f"  {rel:26s} BULUNAMADI")
        continue
    hsh = sha12(fp)
    if hsh == ph:
        etik = "PATCHED4 ✓"
    elif hsh == ORIJINAL_APP.get(rel):
        etik = "ORIJINAL"
    else:
        etik = "FARKLI (ne patched4 ne orijinal)"
    p(f"  {rel:26s} {hsh}  {etik}")

# --- Kural 3: agent_outputs yazilabilir ------------------------------------
p()
tmp = os.path.join(HERE, "tmp")
try:
    os.makedirs(tmp, exist_ok=True)
    probe = os.path.join(tmp, "_probe.txt")
    with open(probe, "w", encoding="utf-8") as f:
        f.write("probe")
    os.unlink(probe)
    p("[Kural 3] agent_outputs yazilabilir         : OK (tmp/ icinde probe yazildi+silindi)")
except Exception as e:
    ok = False
    p(f"[Kural 3] agent_outputs yazilabilir         : FAIL — {type(e).__name__}: {e}")

p()
p("[Kural 2] Bu script salt-okur calisti; mevcut hicbir dosyaya dokunulmadi.")
p("[Not]     TEMP/TMP'i agent_outputs\\tmp'ye ayirarak test_core_real.py'yi")
p("          kosarsaniz testin gecici dizinleri de Kural 3'e uyar misol olur.")

report = os.path.join(HERE, f"verify_report_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt")
with open(report, "w", encoding="utf-8") as f:
    f.write("\n".join(_lines) + "\n")

p()
p(f"Rapor: {os.path.relpath(report, ROOT)}")
p()
p(f"SONUC: {'TUM KONTROLLER GECTI' if ok else 'SORUN VAR — FAIL/FARKLI satirlarina bakin'}")
sys.exit(0 if ok else 1)
