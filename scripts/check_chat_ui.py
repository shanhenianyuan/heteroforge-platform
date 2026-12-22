"""Playwright regression against the built portal and a controlled streaming DOM.
Run from repository root after npm run build. No credentials or model calls.
"""
from pathlib import Path
import os
import threading
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from playwright.sync_api import sync_playwright

class Local(SimpleHTTPRequestHandler):
    def log_message(self,*args): pass

def check():
    root=Path(__file__).resolve().parents[1]/"frontend/dist"
    assert (root/"index.html").is_file()
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(Local,directory=str(root)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=os.getenv("CHROME_BIN"),headless=True)
            page=browser.new_page(viewport={"width":1440,"height":900})
            page.set_default_timeout(4000)
            page.on("pageerror",lambda e:print(str(e)[:180]))
            page.route("**/api/**",lambda route:route.fulfill(body="[]",content_type="application/json"))
            html="""<!doctype html><body style="margin:0">
            <main data-conversation-content data-conversation-variant="main">
              <div data-conversation-scroll style="height:calc(100vh - 60px);overflow:auto">
                <article data-chat-flow style="white-space:pre-wrap;line-height:24px">stream</article>
              </div><textarea data-composer-input></textarea>
            </main></body>"""
            page.route("**/dsh/**",lambda route:route.fulfill(content_type="text/html",body=html))
            page.goto(f"http://127.0.0.1:{server.server_port}/?hforge_dsh_token=test-only")
            page.locator("iframe").wait_for()
            page.locator(".studio-status").wait_for(state="hidden")
            assert "token" not in page.url
            f=page.frames[1]
            def grow():
                f.evaluate("""async()=>{for(let i=0;i<10;i++){
                  document.querySelector('[data-chat-flow]').firstChild.appendData('line\\n'.repeat(20))
                  await new Promise(requestAnimationFrame)
                }}""")
                page.wait_for_timeout(100)
            port=f.locator('[data-conversation-scroll]')
            end='el=>el.scrollHeight-el.clientHeight-el.scrollTop'
            grow()
            assert port.evaluate(end)<2 and port.evaluate("el=>el.scrollTop")>2000
            page.mouse.move(350,250)
            page.mouse.wheel(0,-630)
            page.locator('.studio-resume').wait_for()
            page.wait_for_timeout(180)
            pos=port.evaluate("el=>el.scrollTop")
            grow()
            assert port.evaluate("el=>el.scrollTop")==pos and port.evaluate(end)>4000
            page.locator('.studio-resume').click()
            page.wait_for_timeout(100)
            assert port.evaluate(end)<2
            f.locator('textarea').fill('draft')
            page.locator('.studio-bar nav button').nth(1).click()
            page.locator('.hf-desktop-tabs button').first.click()
            assert f.locator('textarea').input_value()=='draft'
            page.get_by_label('增大字号',exact=True).click()
            assert f.locator('textarea').evaluate('el=>getComputedStyle(el).fontSize')=='18px'
            page.get_by_label('专注模式',exact=True).click()
            assert page.locator('iframe').bounding_box()['height']==900
            f.locator('textarea').press('Escape')
            page.get_by_label('专注模式',exact=True).wait_for()
            page.set_viewport_size({"width":390,"height":844})
            grow()
            assert port.evaluate(end)<2 and page.evaluate("document.documentElement.scrollWidth")==390
            assert f.locator('textarea').bounding_box()['y']<844
            page.unroute('**/dsh/**')
            page.reload()
            page.get_by_text('重新连接',exact=True).wait_for()
            page.route("**/dsh/**",lambda route:route.fulfill(content_type="text/html",body=html))
            page.get_by_text('重新连接',exact=True).click()
            page.locator(".studio-status").wait_for(state="hidden")
            browser.close()
            print('PASS: token cleanup, streamed text, pause/resume, draft, zoom, focus, mobile, retry')
    finally:
        server.shutdown()
        server.server_close()

if __name__=='__main__':check()
