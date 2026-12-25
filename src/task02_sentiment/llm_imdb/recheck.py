"""Development-only revision of the shared JSON output instruction."""
import asyncio
import json
from .client import Client
from .data import OUT, PRIVATE, config
from .prompts import messages
from .smoke import load
from .storage import Ledger


def revised(q, text, shots):
    turns = messages(q,text,shots)
    if q in ('Q3','Q4'):
        turns[0]['content'] += (
            '\nYour entire response must be exactly one of these two raw strings: '
            '{"label":0} or {"label":1}. Start with { and end with }. '
            'Never use backticks, Markdown code fences, or a language tag.')
    return turns


def settings(limit):
    return config('providers') | dict(live=True,max_requests=limit,retries=0,
        max_billed_input_tokens=1048576,max_billed_output_tokens=32,
        input_points_per_million=0,output_points_per_million=0,
        concurrency=4,rpm=480,version='imdb-en-v2')


class Dev(Client):
    def prepare(self,row,q,examples):
        if row['role']!='validation':
            raise ValueError('Development only')
        return revised(q,row['text'],examples)


async def check():
    dev,shots=load()
    ledger=Ledger(PRIVATE/'recheck/v2.sqlite')
    client=Dev(settings(20),ledger)
    await asyncio.gather(*(client.classify(r,q,shots) for r in dev for q in ('Q3','Q4')))
    stats=dict(ledger.totals(),counts=ledger.db.execute(
        "SELECT json_extract(meta,'$.prompt'),status,state,count(*) FROM attempts GROUP BY 1,2,3").fetchall())
    print(stats)
    (OUT/'smoke/recheck_v2.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    ledger.db.close()
