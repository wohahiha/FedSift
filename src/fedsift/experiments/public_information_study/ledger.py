"""Transactional coordinator ledger and atomic comparison-block admission."""
from __future__ import annotations
import json,sqlite3,time,zlib
from .common import *

def decode_payload(value):
    if isinstance(value,bytes) and value.startswith(b'PSGZ1'):
        return json.loads(zlib.decompress(value[5:]))
    return json.loads(value)

class Ledger:
    def __init__(self,path=None):
        self.db=sqlite3.connect(path or OUT/'ledger.sqlite',timeout=30)
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS blocks(id TEXT PRIMARY KEY,stage TEXT,payload TEXT,state TEXT,attempt TEXT,node TEXT);
        CREATE TABLE IF NOT EXISTS attempts(id TEXT PRIMARY KEY,block TEXT,node TEXT,state TEXT,lease REAL,created REAL,receipt TEXT);
        CREATE TABLE IF NOT EXISTS results(uid TEXT PRIMARY KEY,status TEXT,body BLOB,attempt TEXT,hash TEXT);
        CREATE TABLE IF NOT EXISTS commits(block TEXT PRIMARY KEY,attempt TEXT,created REAL);
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,at REAL,event TEXT,detail TEXT);
        ''')
    def log(self,event,detail):self.db.execute('INSERT INTO audit(at,event,detail) VALUES(?,?,?)',(time.time(),event,json.dumps(detail)))
    def add(self,stage,payload):
        bid=digest(payload)
        self.db.execute('INSERT OR IGNORE INTO blocks VALUES(?,?,?,?,?,?)',(bid,stage,b'PSGZ1'+zlib.compress(json.dumps(payload,separators=(',',':')).encode(),3),'queued',None,None));self.db.commit();return bid
    def claim(self,bid,node):
        with self.db:
            row=self.db.execute('SELECT payload,state FROM blocks WHERE id=?',(bid,)).fetchone()
            if row[1]!='queued':return None
            aid=digest([bid,node,time.time_ns()]);deadline=time.time()+120
            self.db.execute('INSERT INTO attempts VALUES(?,?,?,?,?,?,?)',(aid,bid,node,'leased',deadline,time.time(),None))
            self.db.execute('UPDATE blocks SET state=?,attempt=?,node=? WHERE id=?',('leased',aid,node,bid))
            self.log('claim',dict(block=bid,attempt=aid,node=node))
        return dict(attempt=aid,block=bid,lease=deadline,**decode_payload(row[0]))
    def renew(self,aid):
        deadline=time.time()+120
        with self.db:self.db.execute('UPDATE attempts SET lease=? WHERE id=? AND state=?',(deadline,aid,'leased'))
        return deadline
    def requeue(self,bid,reason):
        with self.db:
            row=self.db.execute('SELECT attempt,state FROM blocks WHERE id=?',(bid,)).fetchone()
            if row[1]=='committed':return
            if row[0]:self.db.execute('UPDATE attempts SET state=? WHERE id=?',('superseded',row[0]))
            self.db.execute('UPDATE blocks SET state=?,attempt=NULL,node=NULL WHERE id=?',('queued',bid))
            self.log('requeue',dict(block=bid,reason=reason))
    def commit(self,receipt,records):
        self.last_commit_failures=[]
        bid,aid=receipt['block'],receipt['attempt']
        row=self.db.execute('SELECT payload,attempt,state FROM blocks WHERE id=?',(bid,)).fetchone()
        if row is None:raise ValueError('Receipt block identity')
        payload=decode_payload(row[0]);jobs={job['uid']:job for job in payload['jobs']}
        if set(records)!=set(jobs):raise ValueError('Complete block membership required')
        admitted=row[1]==aid and row[2]!='committed'
        failures=[];seen=set()
        if hasattr(records,'validated_items'):
            stream=records.validated_items()
        else:
            stream=((uid,record,digest(record)) for uid,record in records.items())
        with self.db:
            for uid,record,record_hash in stream:
                if uid not in jobs or uid in seen:raise ValueError('Complete block stream membership required')
                seen.add(uid)
                if record_hash!=receipt['hashes'][uid]:raise ValueError('Result hash mismatch')
                if record['binding']!=jobs[uid]['binding']:raise ValueError('Result input binding mismatch')
                if admitted:
                    self.db.execute('INSERT OR IGNORE INTO results VALUES(?,?,?,?,?)',
                        (uid,record['status'],zlib.compress(json.dumps(record,separators=(',',':')).encode(),3),aid,record_hash))
                    if record['status'] in ('implementation_failure','infrastructure_failure'):failures.append(record)
            if seen!=set(jobs):raise ValueError('Complete block stream membership required')
            if not admitted:
                self.log('late_or_duplicate_receipt',dict(block=bid,attempt=aid));return False
            self.db.execute('INSERT INTO commits VALUES(?,?,?)',(bid,aid,time.time()))
            self.db.execute('UPDATE blocks SET state=? WHERE id=?',('committed',bid))
            self.db.execute('UPDATE attempts SET state=?,receipt=? WHERE id=?',('committed',json.dumps(receipt),aid))
            self.log('commit',dict(block=bid,attempt=aid))
        self.last_commit_failures=failures
        return True
    def get(self,uid):
        row=self.db.execute('SELECT body FROM results WHERE uid=?',(uid,)).fetchone()
        return json.loads(zlib.decompress(row[0])) if row else None
    def queued(self):
        return self.db.execute('SELECT id,stage FROM blocks WHERE state=? ORDER BY rowid',('queued',)).fetchall()
    def active(self):
        return self.db.execute('SELECT b.id,b.attempt,b.node,a.lease FROM blocks b JOIN attempts a ON b.attempt=a.id WHERE b.state=?',('leased',)).fetchall()
    def counts(self):return dict(self.db.execute('SELECT state,count(*) FROM blocks GROUP BY state'))
    def close(self):self.db.close()
