"""Async orchestration with an injected transport; no live runner in stage II."""
import asyncio
import json
import os
import time
from decimal import Decimal

from .data import canonical, sha
from .parser import parse
from .prompts import messages

ENDPOINT = 'https://agi.tongji.edu.cn/v1/chat/completions'


def point_cap(cfg):
    total = Decimal(0)
    for side in ('input','output'):
        rate = cfg[side+'_points_per_million']
        bound = cfg['max_billed_'+side+'_tokens']
        if rate is None or type(bound) is not int or bound <= 0 or Decimal(str(rate)) < 0:
            raise ValueError('Unverified price or billing limit')
        total += Decimal(str(rate)) * bound
    return total / 1_000_000


async def post(cfg, body):
    if cfg['live'] is not True or cfg['endpoint'] != ENDPOINT or cfg['max_requests'] <= 0:
        raise PermissionError('Live transport disabled')
    import requests
    def send():
        if os.environ.get('TONGJI_WIFI_INDEX'):
            from .campus import send_on_wifi
            return send_on_wifi(body, cfg['timeout_s'])
        with requests.Session() as session:
            session.trust_env = False
            r = session.post(ENDPOINT, json=body, timeout=cfg['timeout_s'],
                headers={'Authorization':'Bearer '+os.environ['TONGJI_API_KEY']},
                allow_redirects=False)
            return r.status_code, r.content
    return await asyncio.to_thread(send)


class Client:
    def __init__(self, cfg, ledger, transport=post):
        self.cfg, self.ledger, self.transport = cfg, ledger, transport
        if cfg['rpm'] <= 0 or cfg['concurrency'] < 1:
            raise ValueError('Invalid limits')
        self.gate = asyncio.Semaphore(cfg['concurrency'])
        self.clock = asyncio.Lock()
        self.interval = self.base = 60 / cfg['rpm']
        self.next_at = 0
        self.stop = False

    async def pace(self):
        async with self.clock:
            await asyncio.sleep(max(0,self.next_at-time.monotonic()))
            self.next_at = time.monotonic()+self.interval

    def prepare(self, row, q, examples):
        # Development only. A separate frozen evaluator is required in stage IV.
        if row['role'] != 'validation':
            raise ValueError('Development only')
        return messages(q,row['text'],examples)

    async def classify(self, row, q, examples=()):
        turns = self.prepare(row,q,examples)
        cfg = self.cfg
        if self.transport is post and not cfg['live']:
            raise PermissionError('Offline')
        cap = point_cap(cfg)
        body = dict(**cfg['parameters'], model=cfg['model'], messages=turns)
        meta = dict(id=row['id'], model=cfg['model'], prompt=q, config_sha=sha(canonical(cfg)),
                    request_sha=sha(canonical(body)))
        key = sha(canonical(meta))
        for n in range(1, cfg['retries']+2):
            async with self.gate:
                if self.stop:
                    return 'halted'
                await self.pace()
                if self.stop:
                    return 'halted'
                result = self.ledger.reserve(key,n,meta,cap,cfg)
                if result != 'ok':
                    return result
                start = time.monotonic()
                status = label = usage = None
                raw = b''
                try:
                    status, raw = await self.transport(cfg,body)
                except Exception as exc:
                    # Do not log credential-bearing exception messages or replay timeouts.
                    state = 'unknown:'+type(exc).__name__
                    self.stop = True
                else:
                    if status == 200:
                        try:
                            data = json.loads(raw)
                            usage = data.get('usage')
                            choice = data['choices'][0]
                            if choice.get('finish_reason','stop') != 'stop':
                                raise ValueError('Incomplete output')
                            label = parse(q,choice['message']['content'])
                            state = 'valid'
                        except (ValueError,TypeError,AttributeError,KeyError,IndexError,RecursionError):
                            state = 'invalid'
                        self.interval = max(self.base,self.interval*.95)
                    elif status in (429,500,502,503,504):
                        state = 'retry' if n <= cfg['retries'] else 'exhausted'
                        if status == 429:
                            self.interval = min(self.base*16,self.interval*2)
                            self.next_at = max(self.next_at,time.monotonic()+self.interval)
                            if state == 'exhausted':
                                self.stop = True
                    else:
                        state = 'http_error'
                        self.stop = True
                self.ledger.finish(key,n,state,time.monotonic()-start,status,raw,label,usage)
            if state != 'retry':
                return state
            await asyncio.sleep(2**(n-1))
