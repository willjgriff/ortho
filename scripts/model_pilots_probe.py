#!/usr/bin/env python3
"""sweep/mission_model_pilots_2.md port probe of the served parsers (stdlib, talks to the local vLLM only): a reasoning prompt, a thinking budget of 40,
a tool call, and a 3-turn tool conversation sent back with the reasoning field, so the reasoning / tool parsers and the template's history handling
are checked before any env runs. Prints the split reasoning / content / tool calls and the token counts.
    model_pilots_probe.py <served name> '<chat_template_kwargs json>'"""
import json, sys, urllib.request

model, kw = sys.argv[1], json.loads(sys.argv[2])
TOOLS = [dict(type="function", function=dict(name="bash", description="Run a shell command and return its output.", parameters=dict(type="object", properties=dict(cmd=dict(type="string", description="the command")), required=["cmd"])))]

def chat(messages, **extra):
    body = dict(model=model, messages=messages, temperature=0, max_tokens=extra.pop("max_tokens", 1500), chat_template_kwargs=kw, **extra)
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read()[:600]); return None
    c = r["choices"][0]; m = c["message"]
    print(f"  finish={c['finish_reason']} usage={r['usage'].get('completion_tokens')} reasoning_tokens={((r['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens'))}")
    print(f"  reasoning: {(m.get('reasoning') or m.get('reasoning_content') or '')[:300]!r}")
    print(f"  content: {(m.get('content') or '')[:300]!r}")
    print(f"  tool_calls: {json.dumps(m.get('tool_calls'))[:300]}")
    return m

print("1. reasoning prompt"); chat([dict(role="user", content="What is 17 * 23? Answer with the number.")])
print("2. thinking_token_budget 40"); chat([dict(role="user", content="Is 221 prime? Think it through, then answer yes or no.")], thinking_token_budget=40)
print("3. tool call"); m = chat([dict(role="user", content="Use the bash tool to list the files in the current directory.")], tools=TOOLS)
if m and m.get("tool_calls"):
    tc = m["tool_calls"][0]
    hist = [dict(role="user", content="Use the bash tool to list the files in the current directory."),
            dict(role="assistant", content=m.get("content") or "", tool_calls=[tc], **({"reasoning": m["reasoning"]} if m.get("reasoning") else {})),
            dict(role="tool", tool_call_id=tc["id"], content="verifier.py\nnotes.txt")]
    print("4. after the tool result (history with the reasoning field)"); m2 = chat(hist, tools=TOOLS)
    if m2:
        hist += [dict(role="assistant", content=m2.get("content") or "", **({"tool_calls": m2["tool_calls"]} if m2.get("tool_calls") else {})), dict(role="user", content="Thanks. Now say 'done'.")]
        if m2.get("tool_calls"): hist.insert(-1, dict(role="tool", tool_call_id=m2["tool_calls"][0]["id"], content="ok"))
        print("5. third turn, earlier assistant turn without a reasoning field"); chat(hist, tools=TOOLS)
