"""Local index for independent ball review packages and complete video annotation."""

import argparse
import json
from pathlib import Path
import re

from flask import Flask, jsonify, render_template_string
from werkzeug.middleware.dispatcher import DispatcherMiddleware

from action_recognition.annotator.ball_frame_annotator import create_app as ball_app


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Volleyball annotation workspace</title>
<style>body{margin:0;background:#101820;color:#edf3fa;font:16px system-ui}main{max-width:1150px;margin:auto;padding:28px}h1{margin-top:0}a{color:#73d3ff}p{line-height:1.5}.panel{background:#192632;border:1px solid #344858;border-radius:12px;padding:20px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}.card{background:#182530;border:1px solid #344858;padding:18px;border-radius:10px}.card h3{margin-top:0}.button{display:inline-block;background:#146c48;border:1px solid #268d63;padding:11px 16px;border-radius:7px;color:white;text-decoration:none;margin:5px 8px 5px 0}.muted{color:#b2c2cf;font-size:14px}code{overflow-wrap:anywhere}.tag{font-size:12px;color:#ffd65c}li{margin:8px 0}</style>
<main><h1>Volleyball annotation workspace</h1><p>Four complete recordings. The first match has four separate set videos. Human labels stay separate from predictions.</p>
<section class="panel"><h2>1. Contacts and rallies</h2><p>Watch each video from start to finish. Mark contacts for both court sides, between-rally periods and non-game ranges. Near/far refers to the current court side; teams switch ends after each set.</p>
<a class="button" href="{{ events_url }}">Open full video annotation</a><a href="{{ cached_contacts_url }}">Review existing second-set model proposals</a>
<p class="muted">Space: play/pause · arrows: one frame · Shift+arrows: two seconds · N/F: near/far · S/R/D/E/A/B/G/O: serve/reception/dig/set/attack/block/free ball/other · Z: undo. Labels autosave. Unlabeled time is not automatically a negative label.</p></section>
<section class="panel"><h2>2. Ball boxes</h2><p>Draw every visible volleyball, including spare balls. Mark the active match ball only when certain. Enter saves and advances; 0 confirms no visible ball; Unsure stays unverified. Model hints are not labels.</p>
<div class="grid">{% for row in rows %}<article class="card"><h3>{{ row.name }}</h3><p class="tag">Source group: {{ row.source_video_group }}</p><p>{{ row.verified }} / {{ row.total }} verified</p><a class="button" href="{{ row.url }}">Annotate ball frames</a>{% if row.external_url %}<p class="muted">Reuses the existing corrected 25:00–48:00 packet. Original review file stays in place.</p>{% endif %}</article>{% endfor %}</div></section>
<section class="panel"><h2>Data policy</h2><ul><li>All four sets from en9RD3w5Kw8 belong to one original source group.</li><li>zQwKVRi92yk is reserved as independent validation from the same hall. Other new-hall sources remain unassigned.</li><li>No training or source-label rewrite has run. Never train a ball detector from reconstructed coordinates.</li><li>New media and packages live on D:. Existing second-set files on C: are reused.</li></ul><p class="muted">Workspace: <code>{{ directory }}</code></p></section></main></html>"""


def create_app(collection_path):
    collection_path = Path(collection_path).resolve()
    collection = json.loads(collection_path.read_text(encoding="utf-8"))
    if collection.get("schema") != "annotation_collection_v1":
        raise ValueError("Expected annotation_collection_v1")
    hub = Flask(__name__)
    mounts = {}
    packages = collection["ball_packages"]
    seen = set()
    for package in packages:
        identity = package["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identity) or identity in seen:
            raise ValueError("Invalid or duplicate package ID")
        seen.add(identity)
        if not package.get("external_url"):
            mounts["/ball/" + identity] = ball_app(package["manifest"], package["output"], collection["events_url"], context_video_id=identity)

    def rows():
        result = []
        for package in packages:
            manifest = json.loads(Path(package["manifest"]).read_text(encoding="utf-8"))
            output = Path(package["output"])
            reviews = json.loads(output.read_text(encoding="utf-8"))["frames"] if output.exists() else {}
            result.append({**package, "total": len(manifest["frames"]),
                           "verified": sum(bool(row.get("verified")) for row in reviews.values()),
                           "url": package.get("external_url") or "/ball/" + package["id"] + "/"})
        return result

    @hub.get("/")
    def index():
        return render_template_string(PAGE, **collection, rows=rows(), directory=str(collection_path.parent))

    @hub.get("/api/status")
    def status():
        return jsonify(packages=rows(), training_run=False, source_groups=[source["id"] for source in collection["sources"]])

    hub.wsgi_app = DispatcherMiddleware(hub.wsgi_app, mounts)
    return hub


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--port", type=int, default=5064)
    args = parser.parse_args()
    app = create_app(args.collection)
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
