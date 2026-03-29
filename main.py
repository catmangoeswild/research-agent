"""
Research Agent — 基于 LangGraph 的智能研究助手

工作流：planner → searcher → extractor → synthesizer → reporter
"""
from __future__ import annotations
import json
import sys
from typing import TypedDict, Annotated
from operator import add

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from tavily import TavilyClient

from config import OPENAI_API_KEY, OPENAI_BASE_URL, TAVILY_API_KEY, MODEL_NAME


# ── State 定义 ──────────────────────────────────────────────

class ResearchState(TypedDict):
    topic: str                                    # 研究主题
    sub_questions: list[str]                      # 子问题
    search_results: Annotated[list[dict], add]    # 搜索结果（自动合并）
    extracted_info: list[dict]                    # 提取的关键信息
    report: str                                   # 最终报告


# ── 初始化客户端 ──────────────────────────────────────────────

def get_llm():
    return ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        temperature=0.3,
        max_tokens=4096,
    )


def get_tavily():
    return TavilyClient(api_key=TAVILY_API_KEY)


# ── Node: Planner ────────────────────────────────────────────

def planner(state: ResearchState) -> dict:
    """根据研究主题规划搜索子问题"""
    llm = get_llm()
    topic = state["topic"]

    prompt = f"""你是一个研究规划专家。用户想研究的主题是："{topic}"

请将这个主题拆解为 3-5 个具体的搜索子问题，帮助全面理解这个主题。
每个子问题应该是一个可以被搜索引擎直接查询的问题。

请严格按以下 JSON 格式输出，不要包含任何其他内容：
{{"questions": ["问题1", "问题2", "问题3"]}}"""

    response = llm.invoke([
        SystemMessage(content="你是一个研究规划助手，输出格式为 JSON。"),
        HumanMessage(content=prompt),
    ])

    try:
        result = json.loads(response.content)
        questions = result["questions"][:5]
    except (json.JSONDecodeError, KeyError):
        # fallback: 按行拆分
        questions = [q.strip("- ").strip() for q in response.content.strip().split("\n") if q.strip()][:5]

    print(f"📋 规划了 {len(questions)} 个子问题")
    for i, q in enumerate(questions, 1):
        print(f"   {i}. {q}")

    return {"sub_questions": questions}


# ── Node: Searcher ──────────────────────────────────────────

def searcher(state: ResearchState) -> dict:
    """用 Tavily 搜索每个子问题"""
    tavily = get_tavily()
    results = []

    for q in state["sub_questions"]:
        print(f"🔍 搜索: {q}")
        try:
            resp = tavily.search(q, max_results=3, include_answer=True)
            results.append({
                "question": q,
                "answer": resp.get("answer", ""),
                "results": [
                    {"title": r["title"], "url": r["url"], "content": r["content"][:500]}
                    for r in resp.get("results", [])
                ],
            })
        except Exception as e:
            print(f"   ⚠️ 搜索失败: {e}")
            results.append({"question": q, "answer": "", "results": [], "error": str(e)})

    print(f"✅ 完成 {len(results)} 次搜索")
    return {"search_results": results}


# ── Node: Extractor ─────────────────────────────────────────

def extractor(state: ResearchState) -> dict:
    """从搜索结果中提取关键信息"""
    llm = get_llm()
    search_data = state["search_results"]

    # 把搜索结果拼成文本
    context = ""
    for i, sr in enumerate(search_data, 1):
        context += f"\n### 子问题 {i}: {sr['question']}\n"
        if sr.get("answer"):
            context += f"摘要答案: {sr['answer']}\n"
        for r in sr.get("results", []):
            context += f"- [{r['title']}]({r['url']}): {r['content'][:300]}\n"

    prompt = f"""基于以下搜索结果，为研究主题 "{state['topic']}" 提取关键信息。

搜索结果：
{context}

请提取 5-10 个关键发现，每个包含：
1. 发现的标题
2. 详细说明（2-3句）
3. 来源 URL（如果有）

请严格按 JSON 格式输出：
{{"findings": [{{"title": "...", "detail": "...", "source": "..."}}, ...]}}"""

    response = llm.invoke([
        SystemMessage(content="你是一个信息提取专家，输出格式为 JSON。"),
        HumanMessage(content=prompt),
    ])

    try:
        result = json.loads(response.content)
        findings = result.get("findings", [])
    except json.JSONDecodeError:
        findings = [{"title": "提取结果", "detail": response.content, "source": ""}]

    print(f"📝 提取了 {len(findings)} 个关键发现")
    return {"extracted_info": findings}


# ── Node: Synthesizer ────────────────────────────────────────

def synthesizer(state: ResearchState) -> dict:
    """综合所有信息，生成研究报告"""
    llm = get_llm()

    # 拼装已有信息
    findings_text = ""
    for i, f in enumerate(state["extracted_info"], 1):
        findings_text += f"{i}. **{f['title']}**: {f['detail']}\n"

    sources = []
    for sr in state["search_results"]:
        for r in sr.get("results", []):
            if r["url"] not in [s["url"] for s in sources]:
                sources.append(r)

    sources_text = "\n".join(f"- [{s['title']}]({s['url']})" for s in sources[:15])

    prompt = f"""你是一个学术研究写作专家。请基于以下信息，为研究主题 "{state['topic']}" 生成一份结构化的研究报告。

## 关键发现
{findings_text}

## 参考来源
{sources_text}

请生成一份完整的 Markdown 格式研究报告，包含：
1. **摘要** — 200字左右的概述
2. **关键发现** — 列出主要发现
3. **详细分析** — 深入分析各方面
4. **结论与展望** — 总结和未来方向
5. **参考文献** — 所有引用来源

请直接输出 Markdown 内容，不要用代码块包裹。"""

    response = llm.invoke([
        SystemMessage(content="你是一个学术写作助手，输出格式为 Markdown。"),
        HumanMessage(content=prompt),
    ])

    print("📊 研究报告已生成")
    return {"report": response.content}


# ── Node: Reporter ───────────────────────────────────────────

def reporter(state: ResearchState) -> dict:
    """保存报告到文件"""
    topic = state["topic"]
    report = state["report"]

    # 添加参考文献
    sources = []
    for sr in state["search_results"]:
        for r in sr.get("results", []):
            if r["url"] not in [s["url"] for s in sources]:
                sources.append(r)

    filename = f"report_{topic[:30].replace(' ', '_')}.md"
    filepath = f"/home/byang/.openclaw/workspace/research-agent/{filename}"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"# {topic} — 研究报告\n\n")
        f.write(f"_由 Research Agent 自动生成_\n\n---\n\n")
        f.write(report)
        f.write("\n\n---\n\n## 参考文献\n\n")
        for i, s in enumerate(sources, 1):
            f.write(f"{i}. [{s['title']}]({s['url']})\n")

    print(f"💾 报告已保存: {filepath}")
    return {}


# ── 构建图 ──────────────────────────────────────────────────

def build_graph():
    """构建 LangGraph 工作流"""
    graph = StateGraph(ResearchState)

    graph.add_node("planner", planner)
    graph.add_node("searcher", searcher)
    graph.add_node("extractor", extractor)
    graph.add_node("synthesizer", synthesizer)
    graph.add_node("reporter", reporter)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "searcher")
    graph.add_edge("searcher", "extractor")
    graph.add_edge("extractor", "synthesizer")
    graph.add_edge("synthesizer", "reporter")
    graph.add_edge("reporter", END)

    return graph.compile()


# ── 主入口 ──────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("用法: python main.py <研究主题>")
        print("示例: python main.py '量子计算在药物发现中的应用'")
        sys.exit(1)

    topic = " ".join(sys.argv[1:])
    print(f"\n🔬 Research Agent 启动")
    print(f"📌 主题: {topic}\n")

    graph = build_graph()
    result = graph.invoke({"topic": topic})

    print(f"\n{'='*60}")
    print("📄 研究报告预览（前 500 字）:")
    print(f"{'='*60}")
    print(result["report"][:500])
    print("...\n")


if __name__ == "__main__":
    main()
