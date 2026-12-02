"""Shared helpers: logging, run records, table input and output, multiple-testing adjustments."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from . import __version__

TAB = "\t"
MHC_GRCH37 = ("6", 25.0, 34.0)


def log(msg):
    print(msg, flush=True)


def die(msg):
    sys.exit("!! " + msg)


def _code_fingerprint():
    """sha1 over the package sources."""
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for f in sorted(os.listdir(here)):
        if f.endswith(".py"):
            with open(os.path.join(here, f), "rb") as fh:
                h.update(f.encode())
                h.update(fh.read())
    return h.hexdigest()[:12]


def _git_commit():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           timeout=5)
        if r.returncode != 0:
            return ""
        d = subprocess.run(["git", "-C", here, "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() + ("+dirty" if d.stdout.strip() else "")
    except Exception:
        return ""


def _stat(path):
    try:
        st = os.stat(path)
        return dict(path=os.path.abspath(path), size=st.st_size, mtime=int(st.st_mtime))
    except OSError:
        return dict(path=os.path.abspath(path), missing=True)


def forbid_inside(out, protected):
    """Refuse to write inside a protected directory ('' = no check)."""
    if not protected:
        return
    o = os.path.realpath(out)
    p = os.path.realpath(protected)
    if o == p or o.startswith(p.rstrip("/") + "/"):
        die("output %s is inside the read-only data directory %s" % (out, protected))


def open_run(out_dir, command, params, inputs=(), protected=None, force=False):
    """Create out_dir and write RUN.json; results made with other parameters are first moved to <parent>/_old/."""
    protected = os.environ.get("DCMAP_DATA", "") if protected is None else protected
    forbid_inside(out_dir, protected)
    fp = dict(command=command, params={k: params[k] for k in sorted(params)})
    f = os.path.join(out_dir, "RUN.json")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        old = oldver = None
        if os.path.exists(f):
            try:
                j = json.load(open(f))
                old, oldver = j.get("fingerprint"), j.get("version")
            except Exception:
                old = None
        if (old != fp or oldver != __version__) and not force:
            base = out_dir.rstrip("/")
            keep = os.path.join(os.path.dirname(base), "_old")
            os.makedirs(keep, exist_ok=True)
            new = os.path.join(keep, "%s.v%s.%s" % (os.path.basename(base), oldver or "unknown",
                                                    time.strftime("%Y%m%d_%H%M%S")))
            k = 1
            while os.path.exists(new + ("" if k == 1 else "_%d" % k)):
                k += 1
            new += "" if k == 1 else "_%d" % k
            os.rename(out_dir, new)
            log("[guard] %s held results of %s; kept as %s"
                % (out_dir, "another configuration" if old != fp else "version %s" % oldver, new))
    os.makedirs(out_dir, exist_ok=True)
    rec = dict(fingerprint=fp, version=__version__, code_sha1=_code_fingerprint(), git=_git_commit(),
               started=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(),
               python=sys.version.split()[0], numpy=np.__version__,
               argv=sys.argv, inputs=[_stat(p) for p in inputs if p], finished=None)
    json.dump(rec, open(f, "w"), indent=1, default=str)
    return rec


def close_run(out_dir, rec, **extra):
    rec = dict(rec)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec.update(extra)
    json.dump(rec, open(os.path.join(out_dir, "RUN.json"), "w"), indent=1, default=str)


def write_tsv(df, path, index=False):
    """Write a table through a temporary file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp%d" % os.getpid()
    df.to_csv(tmp, sep=TAB, index=index)
    os.replace(tmp, path)


def is_archived(path):
    """True for paths inside a directory that was moved aside (_old/)."""
    p = path.replace(os.sep, "/")
    return "/_old/" in p or ".stale_" in p


def read_tsv(path, **kw):
    """Read a table written by write_tsv; an empty field is missing and 'NA' is an ordinary name."""
    import pandas as pd
    return pd.read_csv(path, sep=TAB, keep_default_na=False, na_values=[""], **kw)


def bh(p):
    """Benjamini-Hochberg q values; NaN stays NaN."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    o = np.argsort(p[ok], kind="mergesort")
    step = p[ok][o] * m / np.arange(1, m + 1)
    adj = np.minimum(np.minimum.accumulate(step[::-1])[::-1], 1.0)
    r = np.empty(m)
    r[o] = adj
    q[ok] = r
    return q


def holm(p):
    """Holm step-down adjusted P values; NaN stays NaN."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    o = np.argsort(p[ok], kind="mergesort")
    adj = np.minimum(np.maximum.accumulate(p[ok][o] * (m - np.arange(m))), 1.0)
    r = np.empty(m)
    r[o] = adj
    out[ok] = r
    return out


RULES = ("maxT", "bh")


def add_adjusted(C, rule="maxT", by=("trait", "model")):
    """Add P_adj, the multiplicity-adjusted P within trait and model (maxT: P_maxT, or Holm where it is absent; bh:
    Benjamini-Hochberg q), and adj_source. Returns (table, P column, description of the rule)."""
    if rule not in RULES:
        die("--rule must be one of %s" % ", ".join(RULES))
    pcol = "P_sim" if "P_sim" in C.columns and C.P_sim.notna().any() else "P_t"
    C = C.copy()
    if rule == "bh":
        C["P_adj"] = C["q_" + pcol[2:]]
        C["adj_source"] = "BH"
        return C, pcol, "BH q within trait and model"
    by = [b for b in by if b in C.columns]
    hol = C.groupby(by)[pcol].transform(lambda v: holm(v.to_numpy()))
    if "P_maxT" in C.columns:
        has = C.groupby(by).P_maxT.transform(lambda v: v.notna().any())
        C["P_adj"] = np.where(has, C.P_maxT, hol)
        C["adj_source"] = np.where(has, "maxT", "Holm")
    else:
        C["P_adj"] = hol
        C["adj_source"] = "Holm"
    return C, pcol, "family-wise error within trait and model (step-down maxT; Holm where a result has no P_maxT)"


def wilson(k, n, z=1.959964):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def zscore(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return (v - np.nanmean(v)) / (s if s > 0 else 1.0)


def winsor_sd(v, k=5.0):
    """Truncate at mean +- k SD."""
    v = np.asarray(v, float)
    m, s = v.mean(), v.std()
    return np.clip(v, m - k * s, m + k * s) if s > 0 else v.copy()


def parse_regions(s):
    """'6:25-34,19:44.9-45.9' -> [('6', 25.0, 34.0), ...] (Mb)."""
    import re
    out = []
    for r in filter(None, (s or "").split(",")):
        m = re.match(r"(?:chr)?(\w+):([\d.]+)-([\d.]+)$", r.strip())
        if not m:
            die("region format is chr:startMb-endMb, e.g. 6:25-34 (got '%s')" % r)
        out.append((m.group(1), float(m.group(2)), float(m.group(3))))
    return out


def parse_channel(col):
    """'3->4:paracrine' -> ('3', '4', 'paracrine'); 'ch_3_4' -> ('3', '4', '')."""
    import re
    m = re.match(r"\s*(\d+)\s*->\s*(\d+)(?::(\w+))?\s*$", str(col))
    if m:
        return m.group(1), m.group(2), m.group(3) or ""
    m = re.match(r"ch_(\d+)_(\d+)$", str(col))
    if m:
        return m.group(1), m.group(2), ""
    return None
