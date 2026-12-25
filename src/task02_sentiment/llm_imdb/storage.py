"""Persistent per-attempt reservation. Unknown outcomes remain charged at the cap."""
import json
import sqlite3
from decimal import Decimal


class Ledger:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS attempts(
          key TEXT, n INTEGER, meta TEXT, state TEXT, points TEXT, elapsed REAL,
          status INTEGER, label INTEGER, usage TEXT, PRIMARY KEY(key,n));
        CREATE TABLE IF NOT EXISTS responses(key TEXT, n INTEGER, body BLOB,
          PRIMARY KEY(key,n));
        """)

    def reserve(self, key, n, meta, cap, cfg):
        with self.db as db:
            db.execute('BEGIN IMMEDIATE')
            last = db.execute('SELECT n,state FROM attempts WHERE key=? ORDER BY n DESC LIMIT 1',
                              (key,)).fetchone()
            if last != (None if n == 1 else (n-1,'retry')):
                return 'skip'
            values = db.execute('SELECT points FROM attempts').fetchall()
            if len(values) >= cfg['max_requests'] or sum(Decimal(x[0]) for x in values) + cap > Decimal(str(cfg['max_points'])):
                return 'budget'
            db.execute('INSERT INTO attempts(key,n,meta,state,points) VALUES(?,?,?,?,?)',
                       (key,n,json.dumps(meta),'pending',str(cap)))
            return 'ok'

    def finish(self, key, n, state, elapsed, status, raw, label, usage):
        with self.db as db:
            db.execute('INSERT INTO responses VALUES(?,?,?)',(key,n,raw))
            db.execute('UPDATE attempts SET state=?,elapsed=?,status=?,label=?,usage=? WHERE key=? AND n=?',
                       (state,elapsed,status,label,json.dumps(usage),key,n))

    def totals(self):
        rows = self.db.execute('SELECT points,usage FROM attempts').fetchall()
        usage = [json.loads(u) if u else None for _,u in rows]
        known = [u for u in usage if isinstance(u,dict) and all(
            type(u.get(k)) is int and u[k]>=0 for k in ('prompt_tokens','completion_tokens'))]
        return dict(requests=len(rows), missing_usage=len(rows)-len(known),
                    input_tokens=sum(u['prompt_tokens'] for u in known) if known else None,
                    output_tokens=sum(u['completion_tokens'] for u in known) if known else None,
                    reserved_points=str(sum(Decimal(p) for p,_ in rows)))
