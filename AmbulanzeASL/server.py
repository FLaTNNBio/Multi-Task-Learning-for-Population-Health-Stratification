import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import allocator_cp_sat as alloc

import mimetypes

# Fix per Windows: il registro può mappare .js su text/plain
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")

from flask import Flask, request, jsonify, redirect, send_from_directory

# Path base del progetto (cartella di server.py + index.html)
BASE_DIR = Path(__file__).resolve().parent

# Uscita dei processi figli (allocator_cp_sat.py e allocator_v2.py) in utf-8: su Windows, in una pipe,
# Python userebbe cp1252, che non sa scrivere "≈" e storpia gli accenti letti dalla web app
CHILD_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
SCRIPT = BASE_DIR / "allocator_cp_sat.py"
SCRIPT2 = BASE_DIR / "allocator_v2.py"

# ✅ DATA DIR di default (assoluto, su disco)
DEFAULT_DATA_DIR = Path(r"C:\Users\andre\Desktop\Ambulanze_v2\AmbulanzeASL\dataset\data")

# ✅ Cartelle su disco per servire dataset e runs
DATA_DIR_FS = DEFAULT_DATA_DIR
RUNS_DIR_FS = Path(r"C:\Users\andre\Desktop\Ambulanze_v2\AmbulanzeASL\runs")

# ✅ Mount web (URL) per dataset e runs
DATA_MOUNT = "/dataset/data"
RUNS_MOUNT = "/runs"

# Una sola app, con static configurato alla cartella del progetto
app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")


def _which_py():
    return sys.executable


def _exists(p: Path) -> bool:
    try:
        return p.exists()
    except Exception:
        return False


def preflight(base: Path):
    """Controlla i file minimi richiesti dal solver. Ritorna (ok, missing:list, demand_used:str|None)."""
    missing = []
    must = [base / "comuni.csv", base / "od_time_min.csv"]
    for m in must:
        if not _exists(m):
            missing.append(str(m))

    demA = base / "weighted_demand_by_comune_code.csv"
    demB = base / "demand_by_comune_code.csv"
    has_demand = _exists(demA) or _exists(demB)
    if not has_demand:
        missing.append(f"{demA} OR {demB}")

    has_sites = any([
        _exists(base / "sites.csv"),
        _exists(base / "presidi_attuali.csv"),
        _exists(base / "sites_geocoded.csv"),
    ])
    if not has_sites:
        missing.append(
            f"{base / 'sites.csv'} OR ({base / 'presidi_attuali.csv'}[, {base / 'presidi_potenziali.csv'}]) OR {base / 'sites_geocoded.csv'}"
        )

    demand_used = str(demA if _exists(demA) else (demB if _exists(demB) else "")) or None
    return (len(missing) == 0, missing, demand_used)

def _script_for(p: dict) -> Path:
    return SCRIPT2 if str(p.get("algo")) == "2" else SCRIPT


def has_flag(flag: str, script: Path = SCRIPT) -> bool:
    try:
        r = subprocess.run([_which_py(), str(script), "-h"],
                           cwd=BASE_DIR, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=CHILD_ENV)
        h = (r.stdout or "") + "\n" + (r.stderr or "")
        return flag in h
    except Exception:
        return False


def build_cmd(p: dict):
    script = _script_for(p)
    args = [_which_py(), str(script)]

    # DATA DIR (assoluto su disco)
    data_dir = str(DEFAULT_DATA_DIR.resolve())
    args.extend(["--data-dir", data_dir])

    # OUT DIR (auto se vuoto) → path assoluto su disco
    out_dir = p.get("out_dir")
    if not out_dir:
        out_dir = BASE_DIR / "runs" / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        out_dir = (BASE_DIR / out_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    args.extend(["--out-dir", str(out_dir)])

    # Helper per parametri stringa
    def add(k, v):
        if v is None:
            return
        s = str(v).strip()
        if not s:
            return
        args.extend([f"--{k}", s])

    # Parametri standard
    add("T", p.get("T"))
    add("type-speed", p.get("type_speed"))
    add("purchase-costs", p.get("purchase_costs"))
    add("opex-costs", p.get("opex_costs"))
    add("bases", p.get("bases"))
    add("limit-bases", p.get("limit_bases"))
    add("full-coverage", p.get("full_coverage"))
    add("doctor-codes", p.get("doctor_codes"))
    add("doctor-cover", "strict")

    # staff-per-type / doctors-per-type (compat)
    staff = p.get("staff_per_type")
    if staff:
        if has_flag("--staff-per-type"):
            add("staff-per-type", staff)
        else:
            add("doctors-per-type", staff)

    # Medici (budget + modalità)
    if p.get("doctors_total"):
        add("doctors-total", p.get("doctors_total"))
    if has_flag("--doctors-budget-mode"):
        add("doctors-budget-mode", p.get("doctors_budget_mode"))
    if has_flag("--reloc-psaut"):
        add("reloc-psaut", p.get("reloc_psaut"))

    add("psaut-min", p.get("psaut_min"))
    add("psaut-exact", p.get("psaut_exact"))
    add("threads", p.get("threads"))
    add("time-limit-sec", p.get("time_limit_sec"))

    if has_flag("--relax-weights"):
        add("relax-weights", p.get("relax_weights"))

    # turnoff famiglie con medico (se supportato dal solver)
    if has_flag("--turnoff-doctor-families"):
        val = p.get("turnoff_doctor_families")
        if val in ("on", "off"):
            args.extend(["--turnoff-doctor-families", val])

    # ✅ NUOVO: Budget economico (CAPEX+OPEX) e modalità ambito
    #   - dal frontend puoi inviare: budget_total (numero) e budget_mode:
    #       * 'capex'        → mappo a 'purchase' (solo acquistabili)
    #       * 'capex_opex'   → mappo a 'all'      (tutti gli slot attivi)
    #       * oppure direttamente 'purchase' / 'all'
    bt = p.get("budget_total")
    if has_flag("--budget-total") and bt not in (None, "",):
        add("budget-total", bt)
    print(bt)
    bm_in = p.get("budget_mode")
    # === NUOVO: infermieri & coupling AUTO_MED
    if has_flag("--nurses-per-type"):
        add("nurses-per-type", p.get("nurses_per_type"))
    if has_flag("--nurses-total"):
        add("nurses-total", p.get("nurses_total"))
    if has_flag("--nurse-unit-opex"):
        add("nurse-unit-opex", p.get("nurse_unit_opex"))

    # ... già inoltri nurses e auto-med-transport ...
    if has_flag("--auto-med-transport"):
        add("auto-med-transport", p.get("auto_med_transport"))

    # NUOVO: ritardo trasporto (min)
    if has_flag("--auto-transport-delay"):
        add("auto-transport-delay", p.get("auto_transport_delay"))

    if has_flag("--budget-mode") and bm_in not in (None, "",):
        m = str(bm_in).strip().lower()
        if m in ("capex", "purchase"):
            add("budget-mode", "purchase")
        elif m in ("capex_opex", "capex+opex", "capex-opex", "all"):
            add("budget-mode", "all")

    # Obiettivo e lambda: prendi dal frontend, metti default che spende
    obj = p.get("objective") or "max_cover_budget"
    add("objective", obj)

    lc = p.get("lambda_cost")
    print(lc)
    if lc not in (None, "",):
        add("lambda-cost", lc)

    # turnoff-doctor-families: rispetta ciò che arriva (default 'auto')
    if has_flag("--turnoff-doctor-families"):
        val = p.get("turnoff_doctor_families", "auto")
        add("turnoff-doctor-families", val)

    add("turnoff-doctor-families", "auto")
    # Verbose (es. '--verbose')
    vb = p.get("verbose")
    if vb:
        args.append(vb)

    return args, out_dir, Path(data_dir)


# ====== ROUTES ======

# Config per il frontend (ritorna il mount web, NON il path disco)
@app.route("/api/config")
def api_config():
    return jsonify({"data_dir": DATA_MOUNT})


# Servizio file dataset (disco -> web)
@app.route(f"{DATA_MOUNT}/<path:filename>")
def serve_dataset(filename):
    return send_from_directory(DATA_DIR_FS, filename)


# Servizio file run (disco -> web)
@app.route(f"{RUNS_MOUNT}/<path:filename>")
def serve_runs(filename):
    return send_from_directory(RUNS_DIR_FS, filename)


# Avvio di un run
@app.post("/api/run")
def api_run():
    payload = request.get_json(force=True, silent=True) or {}
    args, out_dir, data_dir = build_cmd(payload)

    # preflight prima del run
    ok, missing, demand_used = preflight(data_dir)
    if not ok:
        return jsonify(
            ok=False,
            missing=missing,
            error="Dati mancanti",
            out_dir=str(out_dir),
            cmd=" ".join(shlex.quote(a) for a in args),
        )

    try:
        # stesso run per i due bottoni (algo 1 e 2): uscita del figlio in utf-8 e letta in utf-8
        proc = subprocess.run(args, cwd=BASE_DIR, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=CHILD_ENV)
        # path relativo per link web
        rel = out_dir.relative_to(BASE_DIR)
        out_web = "/" + rel.as_posix()
        return jsonify(
            ok=(proc.returncode == 0),
            out_dir=str(out_dir),
            out_web=out_web,
            stdout=proc.stdout,
            stderr=proc.stderr,
            cmd=" ".join(shlex.quote(a) for a in args),
        )
    except Exception as e:
        return jsonify(
            ok=False,
            error=str(e),
            out_dir=str(out_dir),
            cmd=" ".join(shlex.quote(a) for a in args),
        )


@app.post("/api/evaluate")
def api_evaluate():
    """
    Valuta un piano proposto dall'utente (senza ottimizzare).
    Il payload accetta gli stessi parametri di /api/run + 'plan'.
    """
    payload = request.get_json(force=True, silent=True) or {}

    # OUT dir stile run (così la dashboard riusa gli stessi CSV)
    out_dir = BASE_DIR / "runs" / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    # ---- parametri base (uguali a /api/run) ----
    thresholds_map = alloc.parse_map(payload.get("T"), float) or alloc.parse_map("ROSSO=8,GIALLO=20,VERDE=30,BIANCO=45",
                                                                                 float)
    type_speed = alloc.parse_map(payload.get("type_speed"), float) or alloc.parse_map(
        "AUTO_MED=0.90,AMB_ALS=0.98,AMB_ILS=1.00", float)
    purchase_costs = alloc.parse_map(payload.get("purchase_costs"), float) or alloc.parse_map(
        "AUTO_MED=500000,AMB_ALS=350000,AMB_ILS=250000", float)
    opex_costs = alloc.parse_map(payload.get("opex_costs"), float) or alloc.parse_map(
        "AUTO_MED=250000,AMB_ALS=200000,AMB_ILS=150000", float)

    staff_per_type = alloc.parse_map(payload.get("staff_per_type"), float)
    if not staff_per_type:
        staff_per_type = {"AUTO_MED": 3.0, "AMB_ALS": 3.0, "PSAUT": 6.0}

    doctor_codes_req = alloc.parse_doctor_codes(payload.get("doctor_codes", ""))
    doctor_cover_mode = payload.get("doctor_cover", "off")
    bases = payload.get("bases", "ATT_POT")
    limit_bases = int(payload.get("limit_bases") or 0)
    full_cov = payload.get("full_coverage", "strict")
    psaut_min = int(payload.get("psaut_min") or 0)
    psaut_exact_in = payload.get("psaut_exact")
    psaut_exact = int(psaut_exact_in) if psaut_exact_in not in (None, "",) else None
    reloc_psaut = (str(payload.get("reloc_psaut", "off")).lower() == "on")

    # ---- NOVITÀ: parametri infermieri dal payload ----
    nurses_per_type = alloc.parse_map(payload.get("nurses_per_type"), float) or {}
    nurses_total_in = payload.get("nurses_total")
    nurses_total = float(nurses_total_in) if (nurses_total_in not in (None, "", "null")) else None
    nurse_unit_opex_in = payload.get("nurse_unit_opex")
    nurse_unit_opex = float(nurse_unit_opex_in) if (nurse_unit_opex_in not in (None, "", "null")) else None

    # Piano proposto
    plan = payload.get("plan") or []  # lista di {base_comune, tipo, qty, source}

    # Preflight dati
    ok, missing, _ = preflight(DEFAULT_DATA_DIR)
    if not ok:
        return jsonify(ok=False, error="Dati mancanti", missing=missing)

    try:
        metrics = alloc.evaluate_plan(
            data_dir=DEFAULT_DATA_DIR,
            out_dir=out_dir,
            thresholds_map=thresholds_map,
            type_speed=type_speed,
            purchase_costs=purchase_costs,
            opex_costs=opex_costs,
            bases=bases,
            limit_bases=limit_bases,
            full_coverage=full_cov,
            doctors_per_type=staff_per_type,
            doctor_codes_req=doctor_codes_req,
            doctor_cover_mode=doctor_cover_mode,
            psaut_min=psaut_min,
            psaut_exact=psaut_exact,
            reloc_psaut=reloc_psaut,
            plan=plan,
            # >>> passaggio parametri infermieri <<<
            nurses_per_type=nurses_per_type,
            nurse_unit_opex=nurse_unit_opex,
            nurses_total=nurses_total,
        )
        rel = out_dir.relative_to(BASE_DIR)
        out_web = "/" + rel.as_posix()
        return jsonify(
            ok=True,
            out_dir=str(out_dir),
            out_web=out_web,
            metrics=metrics,
            doctors_used=metrics.get("doctors_used"),
            nurses_used=metrics.get("nurses_used"),
            nurses_total=nurses_total
        )

    except Exception as e:
        return jsonify(ok=False, error=str(e))


# Home → index.html nella stessa cartella di server.py
@app.get("/")
def root():
    return redirect("/index_modular.html", code=302)


# (opzionale) rotta esplicita per index.html, utile se vuoi forzare la sorgente
@app.get("/index.html")
def serve_index():
    return send_from_directory(BASE_DIR, "index_modular.html")


if __name__ == "__main__":
    # debug=True utile in sviluppo; host/porta come usavi tu
    app.run("127.0.0.1", 8001, debug=True)
