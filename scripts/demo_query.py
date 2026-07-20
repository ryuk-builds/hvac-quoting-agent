"""
demo_query.py
Simulates what the n8n HTTP node does when it calls the Qdrant search endpoint.
Runs a hybrid search (dense + sparse RRF) against the catalog, then calls the
LLM to build a structured quote — with hallucination guardrails.

Usage:
    python demo_query.py "Remplacement chauffe-eau 150L avec vannes d'arrêt DN22, 3 coudes 22mm et filtre en Y"

Requirements: same as ingest_catalog.py
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, models

load_dotenv()

COLLECTION = "hvac_catalog"
MARGIN = 0.15
LABOR_RATE = 95.0       # CHF/h
TRAVEL_FLAT = 45.0      # CHF
VAT_RATE = 0.081        # 8.1%
TOP_K = 8               # candidates from Qdrant before LLM filtering

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
qdrant = QdrantClient(
    url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
    api_key=os.environ.get("QDRANT_API_KEY") or None,
)


def embed(text: str) -> list[float]:
    resp = openai_client.embeddings.create(
        model="text-embedding-3-small", input=text
    )
    return resp.data[0].embedding


def sparse_vec(text: str):
    from collections import Counter
    tokens = text.lower().split()
    tf = Counter(tokens)
    return (
        [hash(t) % 65536 for t in tf],
        [float(v) for v in tf.values()],
    )


def hybrid_search(query: str, top_k: int = TOP_K) -> list[dict]:
    dense_vec = embed(query)
    s_indices, s_values = sparse_vec(query)

    results = qdrant.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(query=dense_vec, using="dense", limit=top_k * 2),
            Prefetch(
                query=models.SparseVector(indices=s_indices, values=s_values),
                using="sparse",
                limit=top_k * 2,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return [r.payload for r in results.points]


SYSTEM_PROMPT = """
You are a quoting assistant for a Swiss plumbing/HVAC company.

You will receive:
1. A free-text intervention request (in French)
2. A catalog of matched products from the supplier database

Your task: produce a structured JSON quote.

STRICT RULES:
- Only reference products that appear in the provided catalog list.
- If a needed product is NOT in the catalog list, add it to "missing_items" — do NOT invent a price or reference.
- Never approximate a reference. Exact ref only.
- Quantities must be reasonable estimates for the described work.

Output format (JSON only, no prose):
{
  "line_items": [
    {
      "ref": "...",
      "description": "...",
      "qty": 1,
      "unit": "...",
      "unit_price_chf": 0.00,
      "supplier": "..."
    }
  ],
  "missing_items": [
    "description of needed item not found in catalog"
  ],
  "labor_hours": 0.0,
  "notes": "..."
}
""".strip()


def build_quote(request: str, candidates: list[dict]) -> dict:
    catalog_text = json.dumps(candidates, ensure_ascii=False, indent=2)
    user_msg = f"""Intervention request:
{request}

Available catalog items (only use these):
{catalog_text}
"""
    resp = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
    )
    return json.loads(resp.choices[0].message.content)


def render_quote(request: str, quote: dict) -> str:
    lines = quote.get("line_items", [])
    missing = quote.get("missing_items", [])
    labor_h = quote.get("labor_hours", 0.0)
    notes = quote.get("notes", "")

    materials_subtotal = sum(
        l["qty"] * l["unit_price_chf"] for l in lines
    )
    materials_with_margin = materials_subtotal * (1 + MARGIN)
    labor_cost = labor_h * LABOR_RATE
    subtotal_ht = materials_with_margin + labor_cost + TRAVEL_FLAT
    vat = subtotal_ht * VAT_RATE
    total_ttc = subtotal_ht + vat

    out = []
    out.append("=" * 60)
    out.append("DEVIS / OFFRE DE PRIX")
    out.append("=" * 60)
    out.append(f"Intervention: {request}\n")

    out.append("--- MATÉRIAUX ---")
    for l in lines:
        subtotal = l["qty"] * l["unit_price_chf"]
        out.append(
            f"  [{l['ref']}] {l['description']}"
            f"\n    {l['qty']} {l['unit']} x {l['unit_price_chf']:.2f} CHF = {subtotal:.2f} CHF"
        )
    out.append(f"\nSous-total matériaux (catalogue): {materials_subtotal:.2f} CHF")
    out.append(f"Sous-total matériaux (+ marge 15%): {materials_with_margin:.2f} CHF")

    out.append(f"\n--- MAIN D'OEUVRE ---")
    out.append(f"  {labor_h:.1f}h x {LABOR_RATE:.0f} CHF/h = {labor_cost:.2f} CHF")

    out.append(f"\n--- DÉPLACEMENT ---")
    out.append(f"  Forfait: {TRAVEL_FLAT:.2f} CHF")

    out.append(f"\n--- TOTAUX ---")
    out.append(f"  Sous-total HT:  {subtotal_ht:.2f} CHF")
    out.append(f"  TVA 8.1%:       {vat:.2f} CHF")
    out.append(f"  TOTAL TTC:      {total_ttc:.2f} CHF")

    if missing:
        out.append(f"\n⚠️  ARTICLES MANQUANTS (non trouvés dans le catalogue):")
        for m in missing:
            out.append(f"  - {m}")
        out.append("  → Ces articles doivent être sourcés manuellement avant validation.")

    if notes:
        out.append(f"\nNotes: {notes}")

    out.append("=" * 60)
    return "\n".join(out)


def main():
    if len(sys.argv) < 2:
        request = "Remplacement chauffe-eau 150L avec 2 vannes d'arrêt DN22, 3 coudes 22mm et filtre en Y DN22"
    else:
        request = " ".join(sys.argv[1:])

    print(f"\nRequête: {request}\n")
    print("Recherche dans le catalogue...")
    candidates = hybrid_search(request)
    print(f"  {len(candidates)} articles candidats trouvés via Qdrant RRF.\n")

    print("Génération du devis (LLM avec guardrails)...")
    quote = build_quote(request, candidates)

    rendered = render_quote(request, quote)
    print(rendered)

    # Save output
    out_path = Path(__file__).parent.parent / "output-samples" / "demo_quote.txt"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(rendered)
    print(f"\nDevis sauvegardé: {out_path}")


if __name__ == "__main__":
    main()
