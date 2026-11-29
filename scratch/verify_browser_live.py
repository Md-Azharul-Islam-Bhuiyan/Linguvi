import subprocess
import time
import json
import urllib.request
import tempfile
import shutil
import asyncio
import websockets

tmpdir = tempfile.mkdtemp(prefix="edge_e2e_")
proc = subprocess.Popen(
    [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "--headless=new",
        "--disable-gpu",
        "--remote-debugging-port=9230",
        "--no-first-run",
        "--no-default-browser-check",
        f"--user-data-dir={tmpdir}",
        "http://localhost:3000",
    ],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)


async def run_cdp():
    await asyncio.sleep(2.5)
    pages = json.loads(urllib.request.urlopen("http://127.0.0.1:9230/json").read().decode())
    target = next(p for p in pages if "localhost:3000" in p.get("url", ""))
    async with websockets.connect(target["webSocketDebuggerUrl"]) as ws:
        req_id = 0

        async def eval_js(expr):
            nonlocal req_id
            req_id += 1
            cid = req_id
            await ws.send(
                json.dumps(
                    {
                        "id": cid,
                        "method": "Runtime.evaluate",
                        "params": {"expression": expr, "awaitPromise": True, "returnByValue": True},
                    }
                )
            )
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("id") == cid:
                    return msg.get("result", {}).get("result", {}).get("value")

        # 1. Click AI Detector tab
        res1 = await eval_js(
            "(() => { const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('AI Detector')); if (b) b.click(); return b ? 'clicked AI Detector' : 'not found'; })()"
        )
        print("TAB:", res1)
        await asyncio.sleep(0.3)

        # 2. Paste OpenAI paragraph into textarea and trigger Analyze
        openai_para = (
            "Artificial intelligence is reshaping how students learn—and how educators design classrooms for the future. "
            "Modern adaptive platforms analyze performance in real time, tailoring lessons to each learner's strengths while helping humans focus on deeper mentorship. "
            "Rather than replacing teachers, technology serves as a powerful partner that fosters critical thinking, creativity, and lifelong curiosity."
        )
        await eval_js(
            f"""(() => {{
              const ta = document.querySelector('textarea');
              const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
              setter.call(ta, {json.dumps(openai_para)});
              ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
              return ta.value.length;
            }})()"""
        )
        await asyncio.sleep(0.2)

        # 3. Click Analyze AI Probability and capture intermediate + final meter states!
        res2 = await eval_js(
            "(() => { const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('Analyze AI Probability')); if (b) b.click(); return b ? 'clicked Analyze' : 'not found'; })()"
        )
        print("BTN:", res2)
        for t_step in range(5):
            await asyncio.sleep(0.3)
            snap = await eval_js("document.body.innerText")
            audit_idx = snap.find("ACADEMIC AUDIT")
            print(f"--- T+{0.3*(t_step+1):.1f}s ---\n", snap[audit_idx : audit_idx + 500] if audit_idx >= 0 else snap[:300])

        # 4. Verify red highlight decorations exist in output panel!
        red_spans = await eval_js(
            "[...document.querySelectorAll('.decoration-ai-generated, .decoration-ai-paraphrased')].map(el => el.innerText)"
        )
        print("RED SPANS IN DOM:", len(red_spans), red_spans)


try:
    asyncio.run(run_cdp())
finally:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except Exception:
        proc.kill()
    shutil.rmtree(tmpdir, ignore_errors=True)
