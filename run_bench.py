"""LangChain 1.6.0 tool-search bench. No model provider calls.

Builds a seeded 240-tool catalog (12 domains x 20 actions), then measures:
1. BM25ToolRetriever recall@k on 240 labeled paraphrase queries.
2. Serialized tool-definition tokens: full catalog vs search-only vs
   search + top-5 loaded, priced at GPT-6.3 Astra list rates.
3. End-to-end with a scripted fake chat model: bind vs dispatch loading,
   and whether a tool hidden from a per-user searchable catalog can still
   be called directly when it is registered on the agent.
"""
import itertools
import json
import statistics
import time

from langchain.agents import create_agent
from langchain.agents.middleware import BM25ToolRetriever, ToolSearchMiddleware
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

try:
    import tiktoken
    ENC = tiktoken.get_encoding("cl100k_base")
    def ntok(s): return len(ENC.encode(s))
    TOKENIZER = "cl100k_base (proxy, labeled)"
except Exception:
    def ntok(s): return len(s) // 4
    TOKENIZER = "chars/4 (proxy, labeled)"

DOMAINS = {
    "billing": ("invoice", "charge", "refund", "subscription", "payment method"),
    "crm": ("contact", "deal", "pipeline stage", "note", "company record"),
    "support": ("ticket", "escalation", "sla timer", "macro reply", "csat survey"),
    "inventory": ("sku", "warehouse bin", "stock count", "reorder point", "shipment"),
    "hr": ("employee record", "pto request", "payroll run", "offer letter", "org chart"),
    "legal": ("contract", "nda", "clause library", "signature request", "matter file"),
    "marketing": ("campaign", "audience segment", "landing page", "ad set", "utm link"),
    "devops": ("deploy", "incident", "feature flag", "log stream", "rollback"),
    "data": ("dataset", "pipeline job", "dashboard", "query run", "schema change"),
    "sales": ("quote", "territory", "forecast", "call recording", "discount approval"),
    "finance": ("ledger entry", "expense report", "budget line", "vendor bill", "tax form"),
    "ops": ("work order", "asset tag", "maintenance window", "vendor visit", "checklist"),
}
ACTIONS = ["create", "update", "archive", "search", "export"]
# 12 domains x 5 objects x 4 of 5 actions = 240 tools, seeded rotation.
QUERY_TEMPLATES = {
    "create": "add a new {obj} for the {dom} team",
    "update": "change the details on an existing {obj}",
    "archive": "retire an old {obj} so it stops showing up",
    "search": "find {obj} records matching a filter",
    "export": "download {obj} data as a spreadsheet file",
}

class Args(BaseModel):
    record_id: str = Field(description="Identifier of the target record")
    query: str = Field(default="", description="Free-text filter or payload summary")
    limit: int = Field(default=25, description="Maximum rows to return or process")
    dry_run: bool = Field(default=False, description="Validate only, do not write")

def make_tool(dom, obj, action):
    name = f"{dom}_{action}_{obj.replace(' ', '_')}"
    def fn(record_id: str, query: str = "", limit: int = 25, dry_run: bool = False) -> str:
        return f"{name} executed for {record_id}"
    return StructuredTool.from_function(
        fn, name=name, args_schema=Args,
        description=(f"{action.capitalize()} a {obj} in the {dom} system. "
                     f"Use for {dom} workflows involving {obj} records, "
                     f"including validation, audit logging, and permission checks."))

tools, queries = [], []
for di, (dom, objs) in enumerate(DOMAINS.items()):
    for oi, obj in enumerate(objs):
        for ai, action in enumerate(ACTIONS):
            if (di + oi + ai) % 5 == 4:
                continue
            t = make_tool(dom, obj, action)
            tools.append(t)
            queries.append((QUERY_TEMPLATES[action].format(obj=obj, dom=dom), t.name))
assert len(tools) == 240, len(tools)

def tool_json(t):
    return json.dumps({"name": t.name, "description": t.description,
                       "parameters": t.args_schema.model_json_schema()})

# 1. Retrieval recall + latency
retriever = BM25ToolRetriever(k=10)
lat, hits_at = [], {1: 0, 3: 0, 5: 0, 10: 0}
misses = []
for q, gold in queries:
    t0 = time.perf_counter()
    got = retriever.retrieve(q, tools, None)
    lat.append((time.perf_counter() - t0) * 1000)
    names = [getattr(g, "tool", g).name for g in got]
    for k in hits_at:
        if gold in names[:k]:
            hits_at[k] += 1
    if gold not in names[:5]:
        misses.append({"query": q, "gold": gold, "top5": names[:5]})

# 2. Token accounting
full_tokens = sum(ntok(tool_json(t)) for t in tools)
per_tool = [ntok(tool_json(t)) for t in tools]
search_tool_desc = ("Search the tool catalog for tools matching a query. "
                    "Returns matching tool definitions to call next.")
search_only_tokens = ntok(json.dumps({"name": "tool_search", "description": search_tool_desc,
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}))
top5_tokens = search_only_tokens + 5 * round(statistics.mean(per_tool))
ASTRA_IN, ASTRA_CACHED = 8.0, 0.40  # $ per 1M, OpenAI model page Dec 11 2026
def daily(tokens, rate, reqs=10_000):
    return round(tokens * reqs / 1e6 * rate, 2)

# 3. End-to-end scripted model: bind, dispatch, hidden-tool trap
class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

def scripted(msgs):
    return ScriptedModel(messages=iter(msgs))

def run_agent(loading, script, searchable=None):
    mw = ToolSearchMiddleware(loading=loading, searchable_tools=searchable if searchable is not None else [t.name for t in tools])
    agent = create_agent(scripted(script), tools=tools, middleware=[mw])
    out = agent.invoke({"messages": [("user", "refund invoice inv-9")]})
    return [m.content for m in out["messages"] if getattr(m, "type", "") == "tool"]

gold = "billing_create_invoice" if any(t.name == "billing_create_invoice" for t in tools) else tools[0].name
results_e2e = {}
# bind: model searches, then calls the found tool by name
results_e2e["bind"] = run_agent("bind", [
    AIMessage(content="", tool_calls=[{"name": "tool_search", "args": {"query": "add a new invoice"}, "id": "c1", "type": "tool_call"}]),
    AIMessage(content="", tool_calls=[{"name": gold, "args": {"record_id": "inv-9"}, "id": "c2", "type": "tool_call"}]),
    AIMessage(content="done"),
])
# dispatch: model searches, then runs it through call_tool
results_e2e["dispatch"] = run_agent("dispatch", [
    AIMessage(content="", tool_calls=[{"name": "tool_search", "args": {"query": "add a new invoice"}, "id": "c1", "type": "tool_call"}]),
    AIMessage(content="", tool_calls=[{"name": "call_tool", "args": {"name": gold, "arguments": {"record_id": "inv-9"}}, "id": "c2", "type": "tool_call"}]),
    AIMessage(content="done"),
])
# hidden-tool trap: per-user catalog excludes every billing tool, but all
# 240 tools stay registered on the agent; scripted model calls one directly.
def user_catalog(state, runtime):
    return [t for t in tools if not t.name.startswith("billing_")]
try:
    results_e2e["hidden_direct_call"] = run_agent("bind", [
        AIMessage(content="", tool_calls=[{"name": gold, "args": {"record_id": "inv-9"}, "id": "c1", "type": "tool_call"}]),
        AIMessage(content="done"),
    ], searchable=user_catalog)
except Exception as e:
    results_e2e["hidden_direct_call"] = f"raised: {type(e).__name__}: {e}"

out = {
    "langchain": "1.6.0", "tools": len(tools), "queries": len(queries),
    "tokenizer": TOKENIZER,
    "recall_at_k": {k: round(v / len(queries), 4) for k, v in hits_at.items()},
    "retrieve_ms_p50": round(statistics.median(lat), 3),
    "retrieve_ms_p95": round(sorted(lat)[int(0.95 * len(lat))], 3),
    "misses_at_5": misses[:8], "miss_count_at_5": len(misses),
    "tokens_full_catalog": full_tokens,
    "tokens_per_tool_mean": round(statistics.mean(per_tool), 1),
    "tokens_search_only": search_only_tokens,
    "tokens_search_plus_top5": top5_tokens,
    "reduction_x": round(full_tokens / top5_tokens, 1),
    "daily_10k_full_astra": daily(full_tokens, ASTRA_IN),
    "daily_10k_search_top5_astra": daily(top5_tokens, ASTRA_IN),
    "daily_10k_full_cached": daily(full_tokens, ASTRA_CACHED),
    "daily_10k_search_top5_cached": daily(top5_tokens, ASTRA_CACHED),
    "e2e": {k: (v if isinstance(v, str) else [str(x)[:200] for x in v]) for k, v in results_e2e.items()},
    "gold_tool": gold,
}
print(json.dumps(out, indent=2))
with open("results.json", "w") as f:
    json.dump(out, f, indent=2)
