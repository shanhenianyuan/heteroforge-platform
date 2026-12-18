"""Separate service: mount only on a protected control network."""
import os,json,sqlite3
from fastapi import FastAPI, HTTPException
from .controller import Controller


def create_app(controller):
    app=FastAPI(title='HeteroForge Trusted Evolution Controller')
    @app.post('/events/{action}')
    def event(action:str, envelope:dict):
        handlers={'register':controller.register,'propose':controller.propose,'evidence':controller.submit,'observe':controller.observe,'receipt':controller.receipt,'rollback':controller.rollback}
        if action not in handlers: raise HTTPException(404,'unknown action')
        try: return {'result':handlers[action](envelope)}
        except (ValueError,KeyError,TypeError,sqlite3.IntegrityError): raise HTTPException(400,'invalid or conflicting event')
    @app.get('/state')
    def state(): return controller.snapshot()
    @app.get('/audit')
    def audit(): return controller.audit()
    return app


def factory():
    with open(os.environ['HETEROFORGE_TEC_TRUST_FILE']) as f: trust=json.load(f)
    return create_app(Controller(os.environ['HETEROFORGE_TEC_DB'],trust))
