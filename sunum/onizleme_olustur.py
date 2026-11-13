"""sunum/project içindeki slaytlardan gerçek ölçüde (1920x1080) yerel önizleme sayfası üretir (taşma kontrolü için)."""
import json, pathlib
r = pathlib.Path(__file__).parent / "project"
deck = json.loads((r / "deck.json").read_text(encoding="utf-8"))
css = (r / "deck.css").read_text(encoding="utf-8")
slides = [(r / "slides" / f"{sid}.html").read_text(encoding="utf-8").replace("<aside>", "<aside hidden>") for sid in deck["order"]]
ek = """html,body{margin:0;background:#888}
h1,h2,h3,p,ul,ol{margin:0}
section{width:1920px;height:1080px;position:relative;box-sizing:border-box;overflow:hidden;margin:0 0 40px 0}
aside{display:none} x-shape{display:block}
table{border-collapse:collapse;width:100%} th,td{padding:0.35em 0.6em;text-align:left;border-bottom:1px solid #CFC8B8} th{font-weight:700}"""
html = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Önizleme</title>
<link rel="stylesheet" href="{deck['faces']['dm-sans']['href']}"><style>{css}{ek}</style></head><body>{''.join(slides)}</body></html>"""
(pathlib.Path(__file__).parent / "onizleme.html").write_text(html, encoding="utf-8")
print(len(slides), "slayt")
