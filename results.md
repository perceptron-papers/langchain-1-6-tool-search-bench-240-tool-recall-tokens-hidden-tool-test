# Results (Dec 13, 2026, langchain==1.6.0)

- Catalog: 240 tools, mean 188.8 tokens per definition (cl100k_base proxy)
- Full catalog: 45,324 tokens/request; search + top 5: about 1,003 (45.2x)
- 10k requests/day at Astra list: $3,625.92 full vs $80.24 search+top5;
  cached-input rate: $181.30 vs $4.01
- BM25 recall: @1 25.0%, @3 74.2%, @5 98.8%, @10 99.6% (240 queries)
- Retrieval latency: p50 1.24 ms, p95 1.59 ms
- Bind and dispatch both executed the found tool (scripted model)
- Hidden-tool test: billing_create_invoice excluded from the searchable
  catalog still executed on a direct call
