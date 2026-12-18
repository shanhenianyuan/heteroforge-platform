import json, os, time, logging
from .controller import Controller

def main():
    with open(os.environ['HETEROFORGE_TEC_TRUST_FILE']) as f: trust=json.load(f)
    controller=Controller(os.environ['HETEROFORGE_TEC_DB'],trust)
    while True:
        try: controller.reconcile()
        except Exception: logging.exception('TEC reconciliation failed')
        time.sleep(2)

if __name__=='__main__': main()
