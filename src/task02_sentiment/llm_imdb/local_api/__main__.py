import argparse
import uvicorn
from .service import create,Engine

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    engine=Engine()
    server=uvicorn.Server(uvicorn.Config(create(engine),host='127.0.0.1',port=8765,
                           access_log=False,proxy_headers=False,log_level='warning'))
    if args.verify:
        from .verify import verify
        verify(engine,server)
    else:
        server.run()
