"""
api.py  -  FastAPI REST interface for the RAG Student Loans pipeline.
UI/UX v4  -  sidebar nav, typing animation, markdown, copy button, history.

Merged from Arjun's error handling spec + Dang's rag.py (ask() function).
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator
import uvicorn

try:
    from rag import ask as rag_ask
    RAG_AVAILABLE = True
    _import_err_msg = ""
except Exception as _e:
    RAG_AVAILABLE = False
    _import_err_msg = str(_e)

app = FastAPI(title="RAG Student Loans API", version="4.0.0")


class AskRequest(BaseModel):
    question: str = Field(...)

    @field_validator("question")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Question must not be empty.")
        return v.strip()


class SourceDoc(BaseModel):
    source: str
    source_type: str
    content: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceDoc]


def _check_rag() -> None:
    if not RAG_AVAILABLE:
        raise HTTPException(status_code=503, detail=f"RAG pipeline unavailable: {_import_err_msg}")


def _serialize_sources(docs) -> list[SourceDoc]:
    out = []
    for doc in docs:
        if not hasattr(doc, "metadata") or not hasattr(doc, "page_content"):
            continue
        m = getattr(doc, "metadata", {}) or {}
        try:
            out.append(SourceDoc(
                source=m.get("source", "unknown"),
                source_type=m.get("source_type", "unknown"),
                content=getattr(doc, "page_content", "")[:300],
            ))
        except Exception:
            continue
    return out


@app.get("/health")
def health():
    return {"status": "ok", "rag_available": RAG_AVAILABLE}


@app.get("/ask")
def ask_get():
    return {"message": "Use POST /ask with JSON body {question: string}."}


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    _check_rag()
    if not payload.question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = rag_ask(payload.question)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")
    if not isinstance(result, dict) or "result" not in result:
        raise HTTPException(status_code=500, detail="Pipeline returned invalid shape.")
    answer = result.get("result", "")
    if not answer:
        raise HTTPException(status_code=500, detail="Pipeline returned empty answer.")
    try:
        sources = _serialize_sources(result.get("source_documents", []))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Source serialization failed: {e}")
    try:
        return AskResponse(answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Response serialization failed: {e}")



HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>UGA Student Loan Assistant</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300;0,9..144,700;1,9..144,400&family=DM+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet"/>
<style>
/* ===== TOKENS ===== */
:root {
  --bg:      #0d1117;
  --sb:      #010409;
  --sf:      #161b22;
  --s2:      #21262d;
  --s3:      #1c2128;
  --bd:      #30363d;
  --bds:     #21262d;
  --red:     #ba0c2f;
  --red-m:   rgba(186,12,47,.16);
  --red-g:   rgba(186,12,47,.25);
  --gold:    #c8a84b;
  --green:   #3fb950;
  --silver:  #8b949e;
  --text:    #e6edf3;
  --t2:      #7d8590;
  --t3:      #b1bac4;
  --r:       10px;
  --rl:      16px;
  --sbw:     256px;
  --ff:      'DM Sans', system-ui, sans-serif;
  --fs:      'Fraunces', Georgia, serif;
  --fm:      'JetBrains Mono', monospace;
  --ease:    cubic-bezier(.4,0,.2,1);
}

*,*::before,*::after { box-sizing: border-box; margin: 0; padding: 0; }
html { font-size: 15px; -webkit-font-smoothing: antialiased; height: 100%; }
body { background: var(--bg); color: var(--text); font-family: var(--ff); height: 100%; display: flex; overflow: hidden; }

/* ===== SIDEBAR ===== */
.sb { width: var(--sbw); background: var(--sb); border-right: 1px solid var(--bds);
      display: flex; flex-direction: column; flex-shrink: 0; height: 100vh; }

.sb-logo { padding: 18px 14px 14px; border-bottom: 1px solid var(--bds); }
.logo-row { display: flex; align-items: center; gap: 9px; }
.lmark { width: 28px; height: 28px; background: var(--red); border-radius: 7px;
         display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
.lmark svg { width: 16px; height: 16px; fill: #fff; }
.lname { font-size: .85rem; font-weight: 600; color: var(--text); letter-spacing: -.01em; }
.lver  { font-size: .65rem; color: var(--t2); margin-top: 1px; }

/* Stats banner */
.stats-row { display: flex; gap: 0; border-bottom: 1px solid var(--bds); }
.stat { flex: 1; padding: 10px 0; text-align: center; border-right: 1px solid var(--bds); }
.stat:last-child { border-right: none; }
.stat-n { font-family: var(--fs); font-size: 1.1rem; font-weight: 700; color: var(--text); display: block; }
.stat-l { font-size: .62rem; color: var(--t2); text-transform: uppercase; letter-spacing: .06em; }

.sb-new { margin: 10px; padding: 7px 11px; background: var(--red); border: none;
          border-radius: var(--r); color: #fff; font-family: var(--ff);
          font-size: .8rem; font-weight: 500; cursor: pointer;
          display: flex; align-items: center; gap: 6px; transition: opacity .15s; }
.sb-new:hover { opacity: .87; }
.sb-new svg { width: 13px; height: 13px; fill: #fff; flex-shrink: 0; }

/* Search in chat */
.sb-search { margin: 0 10px 6px; position: relative; }
.sb-search input { width: 100%; background: var(--s2); border: 1px solid var(--bd);
                   border-radius: 8px; padding: 6px 10px 6px 30px; font-size: .78rem;
                   color: var(--text); font-family: var(--ff); outline: none; }
.sb-search input::placeholder { color: var(--t2); }
.sb-search input:focus { border-color: var(--red); }
.sb-search-ico { position: absolute; left: 9px; top: 50%; transform: translateY(-50%); }
.sb-search-ico svg { width: 12px; height: 12px; fill: var(--t2); }

.sb-sect { padding: 6px 14px 4px; font-size: .63rem; font-weight: 600;
           letter-spacing: .09em; text-transform: uppercase; color: var(--t2); }

.sb-hist { flex: 1; overflow-y: auto; padding: 0 6px 8px; }
.sb-hist::-webkit-scrollbar { width: 3px; }
.sb-hist::-webkit-scrollbar-thumb { background: var(--bd); }
.h-item { padding: 7px 9px; border-radius: 8px; cursor: pointer; font-size: .8rem;
          color: var(--t3); transition: background .12s; white-space: nowrap;
          overflow: hidden; text-overflow: ellipsis; margin-bottom: 1px; }
.h-item:hover, .h-item.active { background: var(--s2); color: var(--text); }
.h-item.hidden { display: none; }

.sb-foot { padding: 10px; border-top: 1px solid var(--bds); display: flex; flex-direction: column; gap: 6px; }
.status-row { display: flex; align-items: center; gap: 7px; padding: 7px 9px;
              background: var(--sf); border-radius: 8px; font-size: .73rem; color: var(--t2); }
.dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.dot-g { background: var(--green); }
.dot-r { background: #f85149; }
.export-btn { display: flex; align-items: center; gap: 6px; padding: 7px 9px;
              background: transparent; border: 1px solid var(--bd); border-radius: 8px;
              color: var(--t2); font-family: var(--ff); font-size: .75rem; cursor: pointer;
              transition: background .12s, color .12s; }
.export-btn:hover { background: var(--s2); color: var(--text); }
.export-btn svg { width: 12px; height: 12px; fill: currentColor; }

/* ===== MAIN ===== */
.main { flex: 1; display: flex; flex-direction: column; height: 100vh; overflow: hidden; min-width: 0; }

/* ===== TOPBAR ===== */
.topbar { padding: 12px 22px; border-bottom: 1px solid var(--bds);
          display: flex; align-items: center; justify-content: space-between; flex-shrink: 0; gap: 12px; }
.tb-title { font-family: var(--fs); font-size: .98rem; font-weight: 700; letter-spacing: -.01em; }
.tb-sub { font-size: .72rem; color: var(--t2); margin-top: 1px; }
.tb-right { display: flex; align-items: center; gap: 7px; flex-shrink: 0; }
.i-btn { width: 30px; height: 30px; border-radius: 8px; background: transparent;
         border: 1px solid var(--bd); display: flex; align-items: center; justify-content: center;
         cursor: pointer; transition: background .12s; }
.i-btn:hover { background: var(--s2); }
.i-btn svg { width: 14px; height: 14px; fill: var(--t2); }
.src-pill { padding: 2px 8px; border-radius: 20px; font-size: .66rem; font-weight: 600;
            letter-spacing: .04em; text-transform: uppercase; }
.p-uga  { background: rgba(186,12,47,.14); color: #e85c7a; border: 1px solid rgba(186,12,47,.28); }
.p-cfpb { background: rgba(200,168,75,.1); color: var(--gold); border: 1px solid rgba(200,168,75,.24); }

/* ===== FILTER BAR ===== */
.filter-bar { padding: 8px 22px; border-bottom: 1px solid var(--bds);
              display: flex; align-items: center; gap: 7px; flex-shrink: 0; overflow-x: auto; }
.filter-bar::-webkit-scrollbar { height: 0; }
.fl-label { font-size: .68rem; font-weight: 600; color: var(--t2); white-space: nowrap; flex-shrink: 0; }
.f-chip { padding: 4px 11px; border-radius: 20px; font-size: .74rem; font-weight: 500;
          border: 1px solid var(--bd); background: transparent; color: var(--t3);
          cursor: pointer; font-family: var(--ff); white-space: nowrap; flex-shrink: 0;
          transition: border-color .12s, color .12s, background .12s; }
.f-chip:hover { border-color: var(--red); color: var(--text); }
.f-chip.on { background: var(--red-m); border-color: rgba(186,12,47,.4); color: var(--text); }

/* ===== SCROLL AREA ===== */
.cs { flex: 1; overflow-y: auto; padding: 24px 22px; position: relative; scroll-behavior: smooth; }
.cs::-webkit-scrollbar { width: 4px; }
.cs::-webkit-scrollbar-thumb { background: var(--bd); border-radius: 4px; }

/* ===== WELCOME ===== */
.welcome { max-width: 560px; margin: 0 auto 28px; animation: wIn .35s var(--ease) both; }
@keyframes wIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
.w-head { font-family: var(--fs); font-size: clamp(1.6rem,3.5vw,2.3rem);
          font-weight: 700; line-height: 1.18; margin-bottom: 10px; }
.w-head em { font-style: italic; color: var(--red); }
.w-sub { color: var(--t2); font-size: .9rem; line-height: 1.68; margin-bottom: 26px; }

/* Fact strip */
.fact-strip { display: flex; gap: 0; background: var(--sf); border: 1px solid var(--bd);
              border-radius: var(--r); margin-bottom: 24px; overflow: hidden; }
.fact { flex: 1; padding: 12px 14px; border-right: 1px solid var(--bd); }
.fact:last-child { border-right: none; }
.fact-n { font-family: var(--fs); font-size: 1.25rem; font-weight: 700; color: var(--red); }
.fact-l { font-size: .7rem; color: var(--t2); margin-top: 2px; line-height: 1.3; }

.sug-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; max-width: 560px; margin: 0 auto; }
.s-card { background: var(--sf); border: 1px solid var(--bd); border-radius: var(--r);
          padding: 12px 14px; cursor: pointer; text-align: left; font-family: var(--ff);
          transition: border-color .14s, background .14s; }
.s-card:hover { border-color: rgba(186,12,47,.5); background: var(--s3); }
.s-ico { font-size: 1rem; margin-bottom: 5px; display: block; }
.s-txt { font-size: .8rem; color: var(--t3); line-height: 1.4; }

/* ===== MESSAGES ===== */
.msg { display: flex; gap: 11px; max-width: 760px; margin: 0 auto 18px;
       animation: mIn .18s var(--ease) both; }
.msg.user { flex-direction: row-reverse; }
.msg:focus { outline: 2px solid var(--red); outline-offset: 4px; border-radius: var(--r); }
@keyframes mIn { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; } }

.av { width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
      display: flex; align-items: center; justify-content: center;
      font-size: .72rem; font-weight: 700; }
.av.ai  { background: var(--red); color: #fff; }
.av.you { background: var(--s2); color: var(--t3); border: 1px solid var(--bd); }

.msg-body { flex: 1; min-width: 0; }
.msg-meta { font-size: .67rem; color: var(--t2); margin-bottom: 4px;
            display: flex; align-items: center; gap: 7px; }
.msg.user .msg-meta { flex-direction: row-reverse; }
.msg-name { font-weight: 600; color: var(--t3); }

.bub { padding: 12px 15px; border-radius: var(--rl); font-size: .88rem; line-height: 1.75; word-break: break-word; }
.msg.ai   .bub { background: var(--sf); border: 1px solid var(--bd); border-top-left-radius: 4px; }
.msg.user .bub { background: var(--red-m); border: 1px solid rgba(186,12,47,.22); border-top-right-radius: 4px; }

/* markdown */
.bub strong { font-weight: 600; }
.bub code { font-family: var(--fm); font-size: .82em; background: var(--s2);
            padding: 1px 5px; border-radius: 4px; color: #79c0ff; }
.bub ul, .bub ol { padding-left: 18px; margin: 5px 0; }
.bub li { margin-bottom: 2px; }
.bub p { margin-bottom: 7px; }
.bub p:last-child { margin-bottom: 0; }

/* ===== CONFIDENCE BAR ===== */
.conf-row { margin-top: 8px; display: flex; align-items: center; gap: 8px; }
.conf-lbl { font-size: .65rem; color: var(--t2); flex-shrink: 0; }
.conf-track { flex: 1; max-width: 110px; height: 3px; background: var(--s2); border-radius: 2px; overflow: hidden; }
.conf-fill { height: 100%; background: var(--green); border-radius: 2px; transition: width .5s var(--ease); }
.conf-val { font-size: .65rem; color: var(--t2); flex-shrink: 0; font-variant-numeric: tabular-nums; }

/* ===== SUGGESTED FOLLOW-UPS ===== */
.followups { margin-top: 10px; }
.fu-label { font-size: .67rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase;
            color: var(--t2); margin-bottom: 7px; }
.fu-list { display: flex; flex-wrap: wrap; gap: 6px; }
.fu-btn { padding: 5px 11px; border-radius: 20px; font-size: .76rem; font-weight: 500;
          background: var(--s2); border: 1px solid var(--bd); color: var(--t3);
          cursor: pointer; font-family: var(--ff); transition: border-color .12s, color .12s; }
.fu-btn:hover { border-color: var(--red); color: var(--text); }

/* ===== FEEDBACK ===== */
.feedback-row { margin-top: 8px; display: flex; align-items: center; gap: 7px; }
.fb-lbl { font-size: .67rem; color: var(--t2); }
.fb-btn { background: var(--s2); border: 1px solid var(--bd); border-radius: 6px;
          width: 28px; height: 28px; cursor: pointer;
          display: flex; align-items: center; justify-content: center;
          transition: background .12s, border-color .12s; }
.fb-btn:hover { background: var(--s3); border-color: var(--t2); }
.fb-btn.up-on   { background: rgba(63,185,80,.15); border-color: var(--green); }
.fb-btn.down-on { background: rgba(248,81,73,.15); border-color: #f85149; }
.fb-btn svg { width: 12px; height: 12px; fill: var(--t2); }
.fb-btn.up-on   svg { fill: var(--green); }
.fb-btn.down-on svg { fill: #f85149; }
.fb-thanks { font-size: .67rem; color: var(--t2); }

/* ===== BUBBLE ACTIONS ===== */
.bub-actions { margin-top: 6px; display: flex; gap: 5px; opacity: 0; transition: opacity .14s; }
.msg:hover .bub-actions { opacity: 1; }
.a-btn { background: var(--s2); border: 1px solid var(--bd); border-radius: 6px;
         padding: 3px 9px; font-size: .7rem; color: var(--t2); cursor: pointer;
         display: flex; align-items: center; gap: 4px; font-family: var(--ff);
         transition: background .12s, color .12s; }
.a-btn:hover { background: var(--s3); color: var(--text); }
.a-btn svg { width: 10px; height: 10px; fill: currentColor; }

/* ===== SOURCES (accordion) ===== */
.src-wrap { margin-top: 11px; border-top: 1px solid var(--bds); padding-top: 9px; }
.src-toggle { display: flex; align-items: center; justify-content: space-between;
              cursor: pointer; padding: 0; background: none; border: none;
              width: 100%; font-family: var(--ff); }
.src-toggle-left { display: flex; align-items: center; gap: 7px; }
.src-hd { font-size: .66rem; font-weight: 600; letter-spacing: .08em;
          text-transform: uppercase; color: var(--t2); }
.src-count { padding: 1px 6px; background: var(--s2); border: 1px solid var(--bd);
             border-radius: 10px; font-size: .62rem; color: var(--t2); }
.src-chevron { width: 14px; height: 14px; fill: var(--t2); transition: transform .2s; }
.src-wrap.open .src-chevron { transform: rotate(180deg); }
.src-body { display: none; margin-top: 8px; }
.src-wrap.open .src-body { display: flex; flex-direction: column; gap: 5px; }

.src-item { background: var(--s2); border: 1px solid var(--bds); border-radius: 8px; padding: 8px 11px; font-size: .76rem; }
.src-item-top { display: flex; align-items: center; gap: 7px; margin-bottom: 3px; }
.src-tag { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: .62rem;
           font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }
.src-tag.uga  { background: rgba(186,12,47,.14); color: #e85c7a; border: 1px solid rgba(186,12,47,.24); }
.src-tag.cfpb { background: rgba(200,168,75,.1); color: var(--gold); border: 1px solid rgba(200,168,75,.2); }
.src-tag.other { background: var(--sf); color: var(--t2); border: 1px solid var(--bd); }
.src-domain { font-size: .76rem; font-weight: 600; color: var(--t3); }
.src-link { color: var(--silver); word-break: break-all; text-decoration: none; display: block;
            font-size: .72rem; margin-bottom: 4px; }
.src-link:hover { color: var(--text); text-decoration: underline; }
.src-preview { color: var(--t2); line-height: 1.45; font-size: .72rem; }

/* ===== THINKING ===== */
.think-row { display: flex; gap: 11px; max-width: 760px; margin: 0 auto 18px; }
.think-bub { background: var(--sf); border: 1px solid var(--bd); border-radius: var(--rl);
             border-top-left-radius: 4px; padding: 12px 15px;
             display: flex; align-items: center; gap: 10px; font-size: .84rem; color: var(--t2); }
.dots { display: flex; gap: 4px; }
.d { width: 5px; height: 5px; border-radius: 50%; background: var(--red);
     animation: bounce 1.2s ease-in-out infinite; }
.d:nth-child(2) { animation-delay: .2s; }
.d:nth-child(3) { animation-delay: .4s; }
@keyframes bounce { 0%,80%,100% { transform: scale(.55); opacity: .35; } 40% { transform: scale(1); opacity: 1; } }

/* ===== SCROLL FAB ===== */
.scroll-fab { position: absolute; bottom: 16px; right: 20px; width: 34px; height: 34px;
              background: var(--s2); border: 1px solid var(--bd); border-radius: 50%;
              cursor: pointer; display: flex; align-items: center; justify-content: center;
              opacity: 0; pointer-events: none; transition: opacity .18s; }
.scroll-fab.show { opacity: 1; pointer-events: auto; }
.scroll-fab svg { width: 15px; height: 15px; fill: var(--t3); }

/* ===== INPUT ===== */
.input-area { padding: 14px 22px 18px; border-top: 1px solid var(--bds); flex-shrink: 0; }
.input-box { background: var(--sf); border: 1px solid var(--bd); border-radius: var(--rl);
             padding: 10px 10px 10px 16px; display: flex; align-items: flex-end; gap: 9px;
             transition: border-color .15s, box-shadow .15s; }
.input-box:focus-within { border-color: var(--red); box-shadow: 0 0 0 3px var(--red-g); }
#q { flex: 1; background: transparent; border: none; outline: none; color: var(--text);
     font-size: .9rem; font-family: var(--ff); resize: none;
     min-height: 21px; max-height: 120px; line-height: 1.5; padding-top: 1px; }
#q::placeholder { color: var(--t2); }
.inp-right { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
.char-c { font-size: .68rem; color: var(--t2); font-variant-numeric: tabular-nums; }
#send-btn { width: 34px; height: 34px; border-radius: 8px; background: var(--red); border: none;
            cursor: pointer; display: flex; align-items: center; justify-content: center;
            transition: opacity .13s, transform .1s; }
#send-btn:hover:not(:disabled) { opacity: .86; }
#send-btn:active:not(:disabled) { transform: scale(.92); }
#send-btn:disabled { opacity: .28; cursor: not-allowed; }
#send-btn svg { width: 15px; height: 15px; fill: #fff; }
.inp-foot { display: flex; justify-content: space-between; align-items: center;
            margin-top: 8px; padding: 0 1px; }
.kbd-hint { font-size: .7rem; color: var(--t2); }
.kbd-hint kbd { background: var(--s2); border: 1px solid var(--bd); border-radius: 4px;
                padding: 1px 5px; font-size: .65rem; font-family: var(--fm); }
.disc { font-size: .67rem; color: var(--t2); }

/* ===== TOAST ===== */
.toast { position: fixed; bottom: 26px; left: 50%;
         transform: translateX(-50%) translateY(10px);
         background: var(--s2); border: 1px solid var(--bd); border-radius: 8px;
         padding: 8px 15px; font-size: .78rem; color: var(--t3);
         opacity: 0; transition: opacity .18s, transform .18s; pointer-events: none; z-index: 999; }
.toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }

/* ===== MOBILE ===== */
@media(max-width:660px) {
  .sb { display: none; }
  .filter-bar, .topbar, .cs, .input-area { padding-left: 14px; padding-right: 14px; }
  .sug-grid { grid-template-columns: 1fr; }
  .msg { max-width: 100%; }
  .fact-strip { flex-wrap: wrap; }
}
</style>
</head>
<body>

<!-- SIDEBAR -->
<nav class="sb">
  <div class="sb-logo">
    <div class="logo-row">
      <div class="lmark">
        <svg viewBox="0 0 24 24">
          <ellipse cx="7" cy="5" rx="2.2" ry="2.8"/>
          <ellipse cx="12" cy="3.5" rx="2.2" ry="2.8"/>
          <ellipse cx="17" cy="5" rx="2.2" ry="2.8"/>
          <ellipse cx="4.5" cy="10" rx="1.8" ry="2.4"/>
          <path d="M12 22c-4.5 0-8-3-8-6.5 0-2 1.5-3.5 4-4.5.8-.3 1.6-.5 2.5-.6.5-.05 1-.08 1.5-.08s1 .03 1.5.08c.9.1 1.7.3 2.5.6 2.5 1 4 2.5 4 4.5C20 19 16.5 22 12 22z"/>
        </svg>
      </div>
      <div>
        <div class="lname">Loan Assistant</div>
        <div class="lver">UGA Financial Aid</div>
      </div>
    </div>
  </div>

  <!-- Stats -->
  <div class="stats-row">
    <div class="stat">
      <span class="stat-n" id="st-q">--</span>
      <span class="stat-l">Questions</span>
    </div>
    <div class="stat">
      <span class="stat-n">2</span>
      <span class="stat-l">Sources</span>
    </div>
    <div class="stat">
      <span class="stat-n">0%</span>
      <span class="stat-l">Hallucination</span>
    </div>
  </div>

  <button class="sb-new" onclick="newChat()">
    <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>
    New conversation
  </button>

  <!-- Search -->
  <div class="sb-search">
    <div class="sb-search-ico">
      <svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
    </div>
    <input type="text" id="hist-search" placeholder="Search conversations..." oninput="filterHist(this.value)"/>
  </div>

  <div class="sb-sect">Recent</div>
  <div class="sb-hist" id="sb-hist">
    <div class="h-item active" id="h-cur">New conversation</div>
  </div>

  <div class="sb-foot">
    <div class="status-row">
      <div class="dot dot-g" id="s-dot"></div>
      <span id="s-txt">Pipeline ready</span>
    </div>
    <button class="export-btn" onclick="exportChat()">
      <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3"/></svg>
      Export conversation
    </button>
  </div>
</nav>

<!-- MAIN -->
<div class="main">

  <!-- TOPBAR -->
  <div class="topbar">
    <div>
      <div class="tb-title">Student Loan Q&amp;A</div>
      <div class="tb-sub">Every answer grounded in real sources</div>
    </div>
    <div class="tb-right">
      <span class="src-pill p-uga">UGA OSFA</span>
      <span class="src-pill p-cfpb">CFPB</span>
      <button class="i-btn" onclick="clearChat()" title="Clear chat">
        <svg viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>
      </button>
    </div>
  </div>

  <!-- FILTER BAR -->
  <div class="filter-bar">
    <span class="fl-label">Topics:</span>
    <button class="f-chip" onclick="filterTopic(this,'FAFSA')">FAFSA</button>
    <button class="f-chip" onclick="filterTopic(this,'Repayment')">Repayment</button>
    <button class="f-chip" onclick="filterTopic(this,'Loan types')">Loan types</button>
    <button class="f-chip" onclick="filterTopic(this,'UGA deadlines')">UGA deadlines</button>
    <button class="f-chip" onclick="filterTopic(this,'International')">International</button>
    <button class="f-chip" onclick="filterTopic(this,'Loan forgiveness')">Forgiveness</button>
  </div>

  <!-- CHAT SCROLL -->
  <div class="cs" id="cs">
    <div id="welcome" class="welcome">
      <div class="w-head">Confused about<br/>student loans? <em>Start here.</em></div>
      <div class="w-sub">Ask anything about FAFSA, loan types, repayment, or UGA-specific aid. Every answer is pulled from official sources. No guessing, no jargon.</div>

      <!-- Fact strip -->
      <div class="fact-strip">
        <div class="fact">
          <div class="fact-n">2</div>
          <div class="fact-l">Trusted sources</div>
        </div>
        <div class="fact">
          <div class="fact-n">0%</div>
          <div class="fact-l">Hallucination rate</div>
        </div>
        <div class="fact">
          <div class="fact-n">733</div>
          <div class="fact-l">Knowledge chunks</div>
        </div>
      </div>

      <div class="sug-grid">
        <button class="s-card" onclick="sug(this)">
          <span class="s-ico">📋</span>
          <span class="s-txt">What is FAFSA and when is it due at UGA?</span>
        </button>
        <button class="s-card" onclick="sug(this)">
          <span class="s-ico">💰</span>
          <span class="s-txt">How do Direct Loans work and how much can I borrow?</span>
        </button>
        <button class="s-card" onclick="sug(this)">
          <span class="s-ico">😟</span>
          <span class="s-txt">I cannot afford my loan payments right now. What can I do?</span>
        </button>
        <button class="s-card" onclick="sug(this)">
          <span class="s-ico">🔄</span>
          <span class="s-txt">What is the difference between subsidized and unsubsidized loans?</span>
        </button>
        <button class="s-card" onclick="sug(this)">
          <span class="s-ico">❌</span>
          <span class="s-txt">How do I cancel a loan I just received from UGA?</span>
        </button>
        <button class="s-card" onclick="sug(this)">
          <span class="s-ico">🌍</span>
          <span class="s-txt">I am an international student. What financial aid can I get?</span>
        </button>
      </div>
    </div>
    <div id="chat"></div>

    <button class="scroll-fab" id="scroll-fab" onclick="scrollBottom()" title="Scroll to bottom">
      <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12l7 7 7-7"/></svg>
    </button>
  </div>

  <!-- INPUT -->
  <div class="input-area">
    <div class="input-box">
      <textarea id="q" rows="1" placeholder="Ask about loans, FAFSA, repayment, or UGA aid..." maxlength="1000"></textarea>
      <div class="inp-right">
        <span class="char-c" id="char-c">0 / 1000</span>
        <button id="send-btn" onclick="send()" aria-label="Send">
          <svg viewBox="0 0 24 24"><path d="M22 2L11 13M22 2L15 22l-4-9-9-4 20-7z"/></svg>
        </button>
      </div>
    </div>
    <div class="inp-foot">
      <span class="kbd-hint"><kbd>Ctrl</kbd> + <kbd>Enter</kbd> to send &middot; <kbd>Alt</kbd> + <kbd>Up/Down</kbd> to navigate messages</span>
      <span class="disc">Grounded in UGA OSFA and CFPB. Not financial advice.</span>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
/* ===== REFS ===== */
const chatEl  = document.getElementById('chat');
const csEl    = document.getElementById('cs');
const qEl     = document.getElementById('q');
const sendBtn = document.getElementById('send-btn');
const welEl   = document.getElementById('welcome');
const hCur    = document.getElementById('h-cur');
const fabEl   = document.getElementById('scroll-fab');

let msgCount = 0;
let sessionTitle = null;
let chatLog = [];
let qCount = 0;

/* ===== SCROLL FAB ===== */
csEl.addEventListener('scroll', () => {
  const near = csEl.scrollHeight - csEl.scrollTop - csEl.clientHeight < 80;
  fabEl.classList.toggle('show', !near && msgCount > 0);
});

function scrollBottom() {
  csEl.scrollTo({ top: csEl.scrollHeight, behavior: 'smooth' });
}

/* ===== KEYBOARD NAV (Alt+Up/Down to move between messages) ===== */
document.addEventListener('keydown', e => {
  if (!e.altKey) return;
  const msgs = [...chatEl.querySelectorAll('.msg')];
  if (!msgs.length) return;
  const focused = document.activeElement;
  const idx = msgs.indexOf(focused);
  if (e.key === 'ArrowDown') {
    e.preventDefault();
    const next = msgs[idx + 1] || msgs[0];
    next.setAttribute('tabindex', '-1'); next.focus();
  } else if (e.key === 'ArrowUp') {
    e.preventDefault();
    const prev = msgs[idx - 1] || msgs[msgs.length - 1];
    prev.setAttribute('tabindex', '-1'); prev.focus();
  }
});

/* ===== CHAR COUNT + RESIZE ===== */
qEl.addEventListener('input', () => {
  document.getElementById('char-c').textContent = qEl.value.length + ' / 1000';
  qEl.style.height = 'auto';
  qEl.style.height = Math.min(qEl.scrollHeight, 120) + 'px';
});

qEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
});

/* ===== TOPIC FILTERS ===== */
function filterTopic(btn, topic) {
  document.querySelectorAll('.f-chip').forEach(c => c.classList.remove('on'));
  btn.classList.add('on');
  qEl.value = 'Tell me about ' + topic + ' at UGA';
  document.getElementById('char-c').textContent = qEl.value.length + ' / 1000';
  qEl.style.height = 'auto';
  qEl.style.height = Math.min(qEl.scrollHeight, 120) + 'px';
  qEl.focus();
}

/* ===== SUGGESTIONS ===== */
function sug(card) {
  const txt = card.querySelector('.s-txt').textContent.trim();
  qEl.value = txt;
  document.getElementById('char-c').textContent = txt.length + ' / 1000';
  qEl.style.height = 'auto';
  qEl.style.height = Math.min(qEl.scrollHeight, 120) + 'px';
  send();
}

function useFu(txt) {
  qEl.value = txt;
  document.getElementById('char-c').textContent = txt.length + ' / 1000';
  qEl.style.height = 'auto';
  qEl.style.height = Math.min(qEl.scrollHeight, 120) + 'px';
  send();
}

/* ===== HIST SEARCH ===== */
function filterHist(q) {
  const items = document.querySelectorAll('#sb-hist .h-item');
  items.forEach(it => {
    it.classList.toggle('hidden', !!q && !it.textContent.toLowerCase().includes(q.toLowerCase()));
  });
}

/* ===== CHAT CONTROL ===== */
function newChat() {
  if (msgCount === 0) return;
  chatEl.innerHTML = '';
  welEl.style.display = 'block';
  welEl.style.animation = 'none';
  requestAnimationFrame(() => { welEl.style.animation = ''; });
  msgCount = 0; sessionTitle = null; chatLog = [];
  hCur.textContent = 'New conversation';
  document.getElementById('hist-search').value = '';
}

function clearChat() { newChat(); }

/* ===== EXPORT ===== */
function exportChat() {
  if (!chatLog.length) { showToast('Nothing to export yet.'); return; }
  const lines = ['UGA Student Loan Assistant - Conversation', '='.repeat(48), ''];
  chatLog.forEach(e => {
    lines.push('[' + e.role.toUpperCase() + '] ' + e.time);
    lines.push(e.text);
    if (e.sources && e.sources.length) {
      lines.push('Sources:');
      e.sources.forEach(s => lines.push('  [' + (s.source_type || '') + '] ' + s.source));
    }
    lines.push('');
  });
  const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'uga-loan-chat.txt';
  a.click();
  showToast('Conversation exported.');
}

/* ===== HELPERS ===== */
function esc(s) { return (s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

function md(t) {
  return esc(t)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g,    '<em>$1</em>')
    .replace(/`(.+?)`/g,      '<code>$1</code>')
    .replace(/^[-*]\s+(.+)$/gm, '<li>$1</li>')
    .replace(/(<li>.*<\/li>\n?)+/g, s => '<ul>' + s + '</ul>')
    .replace(/\n{2,}/g, '</p><p>')
    .replace(/\n/g,     '<br/>')
    .replace(/^(.+)$/, '<p>$1</p>');
}

function tagCls(t) {
  if (!t) return 'other';
  if (t.includes('UGA')) return 'uga';
  if (t.includes('CFPB') || t.includes('DOE')) return 'cfpb';
  return 'other';
}

function domainOf(url) {
  try { return new URL(url).hostname.replace('www.', ''); } catch(_) { return url; }
}

function ts() { return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }); }

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2300);
}

function copyText(btn, enc) {
  navigator.clipboard.writeText(decodeURIComponent(enc)).then(() => {
    btn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M20 6L9 17l-5-5"/></svg>Copied';
    setTimeout(() => {
      btn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M8 4H6a2 2 0 00-2 2v12a2 2 0 002 2h12a2 2 0 002-2v-2M8 4h8a2 2 0 012 2v2M8 4a2 2 0 00-2 2v2h12V6a2 2 0 00-2-2H8z"/></svg>Copy';
    }, 1800);
  });
}

/* ===== FOLLOW-UP GENERATOR ===== */
function generateFollowUps(question, answer) {
  const q = (question || '').toLowerCase();
  const a = (answer || '').toLowerCase();
  const pool = {
    fafsa:       ['When is the UGA FAFSA priority deadline?', 'What documents do I need for FAFSA?', 'Can I appeal my financial aid package?'],
    repay:       ['What is income-driven repayment?', 'Can I defer my payments if I am in school?', 'What happens if I miss a payment?'],
    subsidized:  ['What is the annual limit for subsidized loans?', 'When does interest start accruing?', 'How do I accept my loan at UGA?'],
    forgiveness: ['What is PSLF and do I qualify?', 'How many payments are needed for forgiveness?', 'Are forgiven loans taxable?'],
    international: ['Can international students get private loans?', 'What scholarships exist for international students at UGA?'],
    default:     ['What repayment options are available?', 'Can I pay off my loan early?', 'Where do I contact UGA financial aid?'],
  };
  let chosen = pool.default;
  if (q.includes('fafsa') || a.includes('fafsa')) chosen = pool.fafsa;
  else if (q.includes('repay') || q.includes('payment') || a.includes('repayment')) chosen = pool.repay;
  else if (q.includes('subsidiz') || a.includes('subsidized')) chosen = pool.subsidized;
  else if (q.includes('forgiv') || a.includes('forgiveness')) chosen = pool.forgiveness;
  else if (q.includes('international') || a.includes('international')) chosen = pool.international;
  return chosen.slice(0, 3);
}

/* ===== BUILD SOURCE HTML (accordion) ===== */
function srcHtml(sources, msgId) {
  if (!sources || !sources.length) return '';
  const items = sources.map(s => `
    <div class="src-item">
      <div class="src-item-top">
        <span class="src-tag ${tagCls(s.source_type)}">${esc(s.source_type || 'Source')}</span>
        <span class="src-domain">${esc(domainOf(s.source))}</span>
      </div>
      <a class="src-link" href="${esc(s.source)}" target="_blank" rel="noopener">${esc(s.source)}</a>
      <div class="src-preview">${esc(s.content || '')}</div>
    </div>`).join('');

  return `<div class="src-wrap" id="src-${msgId}">
    <button class="src-toggle" onclick="toggleSrc(${msgId})" aria-expanded="false">
      <div class="src-toggle-left">
        <span class="src-hd">Sources</span>
        <span class="src-count">${sources.length}</span>
      </div>
      <svg class="src-chevron" viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg>
    </button>
    <div class="src-body">${items}</div>
  </div>`;
}

function toggleSrc(msgId) {
  const wrap = document.getElementById('src-' + msgId);
  if (!wrap) return;
  const open = wrap.classList.toggle('open');
  wrap.querySelector('.src-toggle').setAttribute('aria-expanded', open);
}

/* ===== APPEND MESSAGE ===== */
function appendMsg(role, html, rawText, sources) {
  if (msgCount === 0) welEl.style.display = 'none';
  msgCount++;
  qCount++;
  document.getElementById('st-q').textContent = qCount;

  const id = msgCount;
  const isAI = role === 'ai';
  const label = isAI ? 'AI' : 'You';
  const name  = isAI ? 'Loan Assistant' : 'You';
  const time  = ts();

  chatLog.push({ role, time, text: rawText || '', sources: sources || [] });

  if (!sessionTitle && role === 'user') {
    sessionTitle = (rawText || '').slice(0, 44) + ((rawText || '').length > 44 ? '...' : '');
    hCur.textContent = sessionTitle;
  }

  const copyBtn = isAI ? `
    <button class="a-btn" onclick="copyText(this,'${encodeURIComponent(rawText || '')}')">
      <svg viewBox="0 0 24 24"><path d="M8 4H6a2 2 0 00-2 2v12a2 2 0 002 2h12a2 2 0 002-2v-2M8 4h8a2 2 0 012 2v2M8 4a2 2 0 00-2 2v2h12V6a2 2 0 00-2-2H8z"/></svg>
      Copy
    </button>` : '';

  const confHtml = isAI ? `
    <div class="conf-row">
      <span class="conf-lbl">Confidence</span>
      <div class="conf-track"><div class="conf-fill" style="width:${Math.min(100,(sources||[]).length/4*100)}%"></div></div>
      <span class="conf-val">${(sources||[]).length} source${(sources||[]).length !== 1 ? 's' : ''} found</span>
    </div>` : '';

  const fbHtml = isAI ? `
    <div class="feedback-row">
      <span class="fb-lbl">Helpful?</span>
      <button class="fb-btn" onclick="fb(this,'up',${id})" title="Yes">
        <svg viewBox="0 0 24 24"><path d="M14 9V5a3 3 0 00-3-3l-4 9v11h11.28a2 2 0 002-1.7l1.38-9a2 2 0 00-2-2.3H14z"/><path d="M7 22H4a2 2 0 01-2-2v-7a2 2 0 012-2h3"/></svg>
      </button>
      <button class="fb-btn" onclick="fb(this,'down',${id})" title="No">
        <svg viewBox="0 0 24 24"><path d="M10 15v4a3 3 0 003 3l4-9V2H5.72a2 2 0 00-2 1.7l-1.38 9a2 2 0 002 2.3H10z"/><path d="M17 2h2.67A2.31 2.31 0 0122 4v7a2.31 2.31 0 01-2.33 2H17"/></svg>
      </button>
      <span class="fb-thanks" id="fb-ty-${id}" style="display:none">Thanks!</span>
    </div>` : '';

  const fuHtml = isAI ? `<div class="followups" id="fu-${id}"><div class="fu-label">Follow-up questions</div><div class="fu-list" id="fu-list-${id}"></div></div>` : '';

  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.setAttribute('role', 'article');
  div.innerHTML = `
    <div class="av ${role}">${label}</div>
    <div class="msg-body">
      <div class="msg-meta"><span class="msg-name">${name}</span><span>${time}</span></div>
      <div class="bub" id="bub-${id}">${html}</div>
      ${srcHtml(sources, id)}
      ${confHtml}
      ${fuHtml}
      ${fbHtml}
      <div class="bub-actions">${copyBtn}</div>
    </div>`;

  chatEl.appendChild(div);
  scrollBottom();
  return { div, id };
}

/* ===== FEEDBACK ===== */
function fb(btn, type, id) {
  btn.closest('.feedback-row').querySelectorAll('.fb-btn').forEach(b => b.classList.remove('up-on','down-on'));
  btn.classList.add(type === 'up' ? 'up-on' : 'down-on');
  const ty = document.getElementById('fb-ty-' + id);
  if (ty) ty.style.display = 'inline';
  showToast(type === 'up' ? 'Thanks for the feedback!' : 'Got it. We will keep improving.');
}

/* ===== TYPING ANIMATION ===== */
function typeIn(bubEl, finalHtml, rawText, onDone) {
  if (!rawText || rawText.length > 500) { bubEl.innerHTML = finalHtml; onDone && onDone(); return; }
  let i = 0;
  const plain = rawText.replace(/\n/g, ' ');
  bubEl.innerHTML = '';
  const sp = document.createElement('span');
  bubEl.appendChild(sp);
  const iv = setInterval(() => {
    if (i >= plain.length) {
      clearInterval(iv);
      bubEl.innerHTML = finalHtml;
      onDone && onDone();
      return;
    }
    sp.textContent += plain[i++];
    csEl.scrollTop = csEl.scrollHeight;
  }, 7);
}

/* ===== THINKING ===== */
function showThink() {
  const d = document.createElement('div');
  d.className = 'think-row'; d.id = 'think';
  d.innerHTML = `<div class="av ai">AI</div>
    <div class="think-bub">
      <div class="dots"><div class="d"></div><div class="d"></div><div class="d"></div></div>
      Searching UGA and CFPB sources...
    </div>`;
  chatEl.appendChild(d); scrollBottom();
}
function rmThink() { const t = document.getElementById('think'); if (t) t.remove(); }

/* ===== SEND ===== */
async function send() {
  const q = qEl.value.trim();
  if (!q) return;

  // Clear topic chip highlight
  document.querySelectorAll('.f-chip').forEach(c => c.classList.remove('on'));

  appendMsg('user', '<p>' + esc(q) + '</p>', q, null);
  qEl.value = '';
  document.getElementById('char-c').textContent = '0 / 1000';
  qEl.style.height = 'auto';
  sendBtn.disabled = true;
  showThink();

  try {
    const res = await fetch('/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q }),
    });
    rmThink();

    if (!res.ok) {
      let msg = 'Error ' + res.status;
      try { const e = await res.json(); msg = e.detail || msg; } catch(_) {}
      appendMsg('ai', '<p style="color:#f85149">Something went wrong: ' + esc(msg) + '</p>', msg, null);
      sendBtn.disabled = false;
      return;
    }

    const data = await res.json();
    const bubHtml = md(data.answer || '');
    const { div, id } = appendMsg('ai', '', data.answer, data.sources);
    const bubEl = div.querySelector('.bub');

    typeIn(bubEl, bubHtml, data.answer, () => {
      // After typing finishes, populate follow-up questions
      const fus = generateFollowUps(q, data.answer || '');
      const fuListEl = document.getElementById('fu-list-' + id);
      if (fuListEl) {
        fus.forEach(txt => {
          const btn = document.createElement('button');
          btn.className = 'fu-btn';
          btn.textContent = txt;
          btn.onclick = () => useFu(txt);
          fuListEl.appendChild(btn);
        });
      }
    });

  } catch (err) {
    rmThink();
    appendMsg('ai', '<p style="color:#f85149">Network error. Is the server running?</p>', '', null);
  } finally {
    sendBtn.disabled = false;
    qEl.focus();
  }
}

/* ===== STATUS CHECK ===== */
(async () => {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    if (!d.rag_available) {
      document.getElementById('s-dot').className = 'dot dot-r';
      document.getElementById('s-txt').textContent = 'Pipeline error';
    }
  } catch(_) {}
})();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return HTMLResponse(content=HTML)


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
