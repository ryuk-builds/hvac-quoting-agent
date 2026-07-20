# HVAC Quoting Agent — Swiss Supplier Catalog

**n8n + Qdrant hybrid retrieval → zero-hallucination PDF quotes for Swiss plumbing/HVAC companies**

Built as a prototype for a paid engagement spec. Stack: n8n, Qdrant, GPT-4o-mini, Python.

---

## The Problem

A Swiss plumbing/HVAC company needs to generate quotes from free-text French intervention requests. The hard constraint: **exact supplier catalog references only** (Getaz Miauton, Sanitas Troesch, Nussbaum). No approximated refs. No hallucinated prices. Missing products must be flagged, not invented.

Standard LLM prompting fails this — models will confidently fabricate plausible-looking refs. This prototype solves it with a retrieval guardrail.

---

## Architecture

```
POST /hvac-quote
    ↓
[n8n] Validate & sanitize input
    ↓
[n8n] OpenAI text-embedding-3-small → embed request
    ↓
[n8n] Qdrant hybrid search (dense + sparse, RRF fusion) → top-8 catalog candidates
    ↓
[n8n] Extract payloads (guardrail: LLM only sees verified catalog items)
    ↓
[n8n] GPT-4o-mini (temp=0, json_object mode) → structured quote
         • line_items: only refs from the Qdrant result set
         • missing_items: anything needed but not found
    ↓
[n8n] Calculate Swiss pricing totals
         • Materials: catalog price + 15% margin
         • Labor: hours × 95 CHF/h
         • Travel: 45 CHF flat
         • VAT: 8.1% on subtotal HT
    ↓
[n8n] Format markdown quote (PDF-ready)
    ↓
JSON response (import into PDF generator of choice)
```

The **guardrail is structural**: the LLM system prompt says "only use items from the list below," and that list comes exclusively from Qdrant's verified payload — not from the model's parametric knowledge. If a ref isn't in the catalog, it goes into `missing_items`, not into the quote.

---

## Files

```
catalog/
  getaz_sample.json          — 15-item sample catalog (Getaz, Sanitas Troesch, Nussbaum)

workflows/
  hvac_quoting_agent.n8n.json — importable n8n workflow (8 nodes, webhook → response)

scripts/
  ingest_catalog.py           — loads catalog into Qdrant (dense + sparse vectors)
  demo_query.py               — standalone CLI demo of the full pipeline

output-samples/
  demo_quote.txt              — sample output for: "Remplacement chauffe-eau 150L..."
```

---

## Sample Output

**Input:** `Remplacement chauffe-eau 150L avec 2 vannes d'arrêt DN22, 3 coudes 22mm et filtre en Y DN22`

```
--- MATÉRIAUX (références exactes catalogue) ---
  [ST-CHAUFFE-150L] Chauffe-eau électrique 150L (Sanitas Troesch)
    1 pièce × CHF 620.00 = CHF 620.00
  [GM-VAN-BILLE-22] Vanne à bille DN22, laiton PN25 (Getaz Miauton)
    2 pièce × CHF 17.40 = CHF 34.80
  [NU-COUDE-CU-22-90] Coude cuivre 22mm 90° (Nussbaum)
    3 pièce × CHF 2.10 = CHF 6.30
  [NU-FILTRE-Y-22] Filtre en Y DN22, maillage 0.5mm (Nussbaum)
    1 pièce × CHF 22.50 = CHF 22.50
  [GM-ISO-TUBE-22] Manchon isolant mousse 22mm (Getaz Miauton)
    3 mètre × CHF 3.80 = CHF 11.40

Sous-total HT:  CHF 1129.25
TVA 8.1%:       CHF 91.47
TOTAL TTC:      CHF 1220.72

✅ Tous les articles trouvés dans le catalogue — aucune référence inventée.
```

If a product is not in the catalog, the output includes a `missing_items` list and flags it clearly — no invented refs, no guessed prices.

---

## Setup

```bash
pip install qdrant-client openai python-dotenv

# .env
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=              # blank for local
OPENAI_API_KEY=sk-...

# Seed catalog into Qdrant
python scripts/ingest_catalog.py

# Run demo query
python scripts/demo_query.py "Remplacement mitigeur douche + 2 vannes DN15"
```

For the n8n workflow: import `workflows/hvac_quoting_agent.n8n.json`, set `QDRANT_URL` and `QDRANT_API_KEY` in your n8n environment variables, and wire up your OpenAI credential.

---

## Extending to Full Catalogs

The sample has 15 items across 3 suppliers. Production ingestion would:
1. Parse the supplier's Excel/CSV price list (Getaz Miauton exports these)
2. Build the embedding text: `{description} ref {ref} fournisseur {supplier} catégorie {category}`
3. Run `ingest_catalog.py` against the full catalog (hundreds to thousands of items)
4. Enable Qdrant sparse vectors for BM25-style exact-ref matching alongside dense semantic search

The n8n workflow is catalog-size agnostic — Qdrant handles the scale.

---

Built by [ryuk-builds](https://github.com/ryuk-builds) | Portfolio: https://ryuk-ai-automation.surge.sh
