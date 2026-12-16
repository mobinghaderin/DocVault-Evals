"""A minimal blind labelling UI: one item at a time, two binary criteria, keyboard-fast.

docvault-evals annotate serve --queue .runs/<run>/queue.jsonl --annotator alice
"""

from __future__ import annotations

import html
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse

from docvault_evals.annotation.store import Annotation, AnnotationStore, load_queue

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>DocVault annotation</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1d2330}}
.box{{border:1px solid #d6dae3;border-radius:8px;padding:.8rem 1rem;margin:.8rem 0;white-space:pre-wrap}}
.ctx{{font-size:13px;color:#444;max-height:260px;overflow:auto}}
label{{margin-right:1.2rem}} fieldset{{border:1px solid #d6dae3;border-radius:8px;margin:.6rem 0}}
button{{font-size:15px;padding:.45rem 1.2rem}} .muted{{color:#6b7385;font-size:13px}}
</style></head><body>
<p class="muted">{progress} &middot; annotator <b>{annotator}</b> &middot; item <code>{item_id}</code></p>
<h3>Question</h3><div class="box">{question}</div>
<h3>Answer to grade</h3><div class="box">{answer}</div>
<h3>Reference answer</h3><div class="box">{reference}</div>
<details><summary>Sources the system was given ({n_ctx})</summary><div class="box ctx">{contexts}</div></details>
<form method="post" action="/label">
<input type="hidden" name="item_id" value="{item_id}">
<fieldset><legend>Correct: matches the reference, nothing wrong added?</legend>
<label><input type="radio" name="correctness" value="pass" required> Pass</label>
<label><input type="radio" name="correctness" value="fail"> Fail</label></fieldset>
<fieldset><legend>Grounded: every claim supported by the sources?</legend>
<label><input type="radio" name="groundedness" value="pass" required> Pass</label>
<label><input type="radio" name="groundedness" value="fail"> Fail</label></fieldset>
<p><input name="note" placeholder="Optional note" style="width:100%"></p>
<button type="submit">Save and next</button></form></body></html>"""


def create_app(queue_path: str | Path, store_path: str | Path, annotator: str) -> FastAPI:
    queue = load_queue(queue_path)
    store = AnnotationStore(store_path)
    by_id = {q.item_id: q for q in queue}
    app = FastAPI(title="DocVault annotation")

    def remaining() -> list[str]:
        done = {a.item_id for a in store.all() if a.annotator == annotator}
        return [q.item_id for q in queue if q.item_id not in done]

    @app.get("/", response_class=HTMLResponse)
    def next_item() -> str:
        todo = remaining()
        if not todo:
            return "<p>All items labelled. Thank you.</p>"
        q = by_id[todo[0]]
        esc = html.escape
        return PAGE.format(
            progress=f"{len(queue) - len(todo) + 1} / {len(queue)}",
            annotator=esc(annotator),
            item_id=esc(q.item_id),
            question=esc(q.question),
            answer=esc(q.answer or "(empty)"),
            reference=esc(q.reference),
            n_ctx=len(q.contexts),
            contexts=esc("\n\n---\n\n".join(q.contexts)),
        )

    @app.post("/label")
    def label(
        item_id: str = Form(...),
        correctness: str = Form(...),
        groundedness: str = Form(...),
        note: str = Form(""),
    ) -> RedirectResponse:
        if item_id not in by_id:
            raise HTTPException(404, "unknown item")
        for criterion, value in (("correctness", correctness), ("groundedness", groundedness)):
            if value not in ("pass", "fail"):
                raise HTTPException(422, f"{criterion} must be pass or fail")
            store.add(
                Annotation(
                    item_id=item_id,
                    annotator=annotator,
                    criterion=criterion,  # type: ignore[arg-type]
                    label=value == "pass",
                    note=note,
                )
            )
        return RedirectResponse("/", status_code=303)

    @app.get("/progress")
    def progress() -> dict:
        return {"total": len(queue), "remaining": len(remaining())}

    return app
