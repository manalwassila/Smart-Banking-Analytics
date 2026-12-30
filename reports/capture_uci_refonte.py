"""Open the local UCI demo in headless Edge and capture its current pages."""
import base64, json, os, socket, subprocess, sys, tempfile, time, urllib.request
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path
import websocket
from http.server import ThreadingHTTPServer
from threading import Thread
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.web.app import Handler
EDGE=Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
OUT=ROOT/"docs/screenshots/amethyst_luxe_ux_20261222"
OUT.mkdir(parents=True,exist_ok=True)
server=None;browser=None;ws=None;server_thread=None

def wait_http(url,timeout=20):
    end=time.time()+timeout
    while time.time()<end:
        try:
            with urllib.request.urlopen(url,timeout=1) as r:return r.status
        except Exception:time.sleep(.25)
    raise RuntimeError(f"Local endpoint did not start: {url}")

def command(method,params=None,timeout=20):
    global ws
    ident=getattr(command,"seq",0)+1;command.seq=ident
    ws.send(json.dumps({"id":ident,"method":method,"params":params or {}}))
    end=time.time()+timeout
    while time.time()<end:
        msg=json.loads(ws.recv())
        if msg.get("id")==ident:
            if "error" in msg:raise RuntimeError(f"{method}: {msg['error']}")
            return msg.get("result",{})
    raise TimeoutError(method)

def evaluate(expr):
    r=command("Runtime.evaluate",{"expression":expr,"returnByValue":True,"awaitPromise":True})
    return r.get("result",{}).get("value")

def wait_js(expression,timeout=15):
    end=time.time()+timeout
    while time.time()<end:
        if evaluate(expression):return
        time.sleep(.25)
    raise TimeoutError(f"Interface did not settle: {expression}")

def capture(name):
    time.sleep(.5)
    data=command("Page.captureScreenshot",{"format":"png","captureBeyondViewport":False})["data"]
    path=OUT/name;path.write_bytes(base64.b64decode(data));return path

try:
    if os.getenv("UCI_CAPTURE_LIVE","0").strip().lower() in {"1","true","yes"}:
        base_url=os.getenv("UCI_CAPTURE_URL","http://127.0.0.1:8000").rstrip("/")
    else:
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        server_thread=Thread(target=server.serve_forever,daemon=True);server_thread.start()
        base_url=f"http://127.0.0.1:{server.server_port}"
    wait_http(base_url+"/uci/")
    served=json.loads(urllib.request.urlopen(base_url+"/api/uci/version",timeout=5).read())
    served_html=urllib.request.urlopen(base_url+"/uci/",timeout=5).read().decode("utf-8")
    if f'data-ui-build=\"{served["build"]}\"' not in served_html:raise RuntimeError("The current UI build does not match the server API build.")
    if not EDGE.is_file():raise FileNotFoundError(EDGE)
    profile=tempfile.mkdtemp(prefix="sba-uci-edge-")
    browser=subprocess.Popen([str(EDGE),"--headless=new","--disable-gpu","--no-first-run","--no-default-browser-check","--remote-allow-origins=*","--remote-debugging-port=0",f"--user-data-dir={profile}","--window-size=1600,1100","about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    active_port=Path(profile)/"DevToolsActivePort"
    end=time.time()+25;target=None;devtools=None
    while time.time()<end:
        try:
            if active_port.is_file():
                port=active_port.read_text(encoding="utf-8").splitlines()[0]
                devtools=f"http://127.0.0.1:{port}/json/list"
                tabs=json.loads(urllib.request.urlopen(devtools,timeout=1).read())
                target=next((t for t in tabs if t.get("type")=="page"),None)
                if target:break
        except Exception:time.sleep(.25)
    if not target:raise RuntimeError("No Edge DevTools page was returned.")
    ws=websocket.create_connection(target["webSocketDebuggerUrl"],timeout=20,origin="http://localhost")
    command("Page.enable");command("Runtime.enable")
    command("Page.navigate",{"url":base_url+"/uci/"})
    time.sleep(3)
    wait_js("!document.querySelector('#kpis .loading')")
    results=[]
    results.append(("dashboard.png",capture("dashboard.png")))
    results.append(("clients.png",None))
    for page,name,wait in [("portfolio","portfolio.png",1.5),("clients","clients.png",1.5),("scoring","scoring.png",1.2),("factors","factors.png",1.5),("history","history.png",1.5),("reports","reporting.png",1.5),("governance","governance.png",2.0),("help","help.png",1.0)]:
        evaluate(f"document.querySelector('[data-page=\"{page}\"]')?.click()")
        time.sleep(wait)
        ready={"portfolio":"#portfolio-limits .bars, #portfolio-limits .empty-state","clients":"#client-table .table-wrap","factors":"#shap-global .table-wrap, #shap-global .empty-state","history":"#history-table .table-wrap","reports":"#report-kpis .report-kpi","governance":"#model-summary .model-metric"}.get(page)
        if ready:wait_js(f"Boolean(document.querySelector('{ready}'))")
        if page=="scoring":
            evaluate("document.querySelector('#new-profile').open=true")
            time.sleep(.4)
        results.append((name,capture(name)))
        if page=="clients":
            evaluate("document.querySelector('#client-table button')?.click()")
            time.sleep(.7)
            results.append(("client_detail.png",capture("client_detail.png")))
            evaluate("show('clients')")
            time.sleep(.6)
        if page=="history":
            evaluate("document.querySelector('#history-table button')?.click()")
            time.sleep(.7)
            results.append(("history_detail_shap.png",capture("history_detail_shap.png")))
        if page=="governance":
            for tab,name in (("methods","model_comparison.png"),("quality","data_quality.png"),("methodology","model_limits.png")):
                evaluate(f"document.querySelector('[data-gov=\"{tab}\"]')?.click()")
                time.sleep(1.0)
                if tab=="quality":wait_js("Boolean(document.querySelector('#quality-kpis .quality-card'))")
                results.append((name,capture(name)))
            evaluate("document.querySelector('[data-gov=\"engine\"]')?.click()")
            time.sleep(.4)
            results.append(("model_performance.png",capture("model_performance.png")))
            evaluate("document.querySelector('#gov-engine details.tech-details').open=true")
            time.sleep(.5)
            results.append(("model_technical.png",capture("model_technical.png")))
    # Check responsive navigation at a narrow phone viewport without submitting forms.
    command("Emulation.setDeviceMetricsOverride",{"width":390,"height":844,"deviceScaleFactor":1,"mobile":True})
    evaluate("document.querySelector('[data-page=\"dashboard\"]')?.click()")
    wait_js("!document.querySelector('#kpis .loading')")
    results.append(("dashboard_mobile.png",capture("dashboard_mobile.png")))
    body=evaluate("document.body.innerText.slice(0,2500)")
    (OUT/"browser_text_check.txt").write_text(str(body),encoding="utf-8")
    print("CAPTURES",*[str(path) for _,path in results if path],sep="\n")
    print("BROWSER_TEXT",str(body).replace("\n"," | ")[:1200])
finally:
    if ws:
        try:ws.close()
        except Exception:pass
    if browser and browser.poll() is None:
        browser.terminate()
        try:browser.wait(timeout=5)
        except subprocess.TimeoutExpired:browser.kill()
    if server:
        server.shutdown();server.server_close()
