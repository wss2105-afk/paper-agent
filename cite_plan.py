"""인용 자동 삽입용 자료 수집과 프롬프트 구성.

우선순위
  1순위  내 논문(사이드바에 올린 내 논문)에서 내가 실제로 인용했던 문헌.
         프로젝트 라이브러리에 그 문헌의 원문 PDF가 있으면 원문을 찾아 대조한다.
  2순위  프로젝트 라이브러리 문헌 — 내 논문의 요지와 맞는 것을 앞에 둔다.
  3순위  외부 검색 결과(선택).

Streamlit에 의존하지 않는다(단위 테스트 가능).
"""
import re

from rag import tokenize

_YEAR = r"(?:19|20)\d{2}[a-z]?"
_LATIN = r"[A-Z][A-Za-z'’\-]+"
_KO = r"[가-힣]{2,4}"
_NAME_RE = re.compile(rf"{_LATIN}|[가-힣]{{2,}}")
_PAREN_RE = re.compile(r"\(([^()]{3,300})\)")
_PART_RE = re.compile(rf"^(?P<auth>.+?)[,\s]\s*(?P<year>{_YEAR})\b")
_NARR_RE = re.compile(rf"\((?P<year>{_YEAR})(?:\s*[,:]\s*(?:pp?\.)?\s*[\d\-–]+)?\)")
_LATIN_TAIL_RE = re.compile(
    rf"({_LATIN}(?:(?:,\s*|,?\s+(?:and|&)\s+){_LATIN})*)(?:,?\s+et al\.?)?(?:['’]s)?\s*$")
_KO_ETAL_RE = re.compile(r"\s*(?:외|등)(?:\s*\d+\s*인)?\s*$")
_KO_RUN_RE = re.compile(r"([가-힣]+)\s*$")
_KO_PREV_RE = re.compile(rf"({_KO}?)(?:[와과]\s+|\s*[,·]\s*)$")
_REFS_HEAD_RE = re.compile(r"참\s*고\s*문\s*헌|References|REFERENCES|Bibliography")
_LEAD_RE = re.compile(r"^(?:e\.g\.,?|i\.e\.,?|see also|see|cf\.|예:|예를 들어,?|참조:?)\s*", re.I)
# 문장 첫머리의 대문자 단어가 저자명으로 잡히는 것을 막는다
_STOP = {
    "however", "although", "according", "in", "the", "as", "see", "also", "while",
    "since", "thus", "for", "but", "and", "both", "following", "based", "similarly",
    "moreover", "furthermore", "additionally", "table", "figure", "fig", "study",
    "studies", "research", "et", "al", "eds", "ed", "vol", "pp",
}


def _names(text):
    return [n for n in _NAME_RE.findall(text) if n.lower() not in _STOP]


def _context(text, start, end, before=260, after=90):
    return " ".join(text[max(0, start - before): end + after].split())


def extract_citations(text):
    """본문에서 (저자, 연도) 인용을 찾는다.
    반환: [{"names": [...], "year": "2020", "label": "Kim & Lee (2020)", "context": 주변 문장,
            "paren": 괄호 인용 여부}]  — (첫 저자, 연도) 기준으로 중복 제거."""
    found = {}

    def add(names, year, label, start, end, paren):
        if not names:
            return
        key = (names[0].lower(), year)
        if key not in found:
            found[key] = {"names": names, "year": year, "label": label,
                          "context": _context(text, start, end), "paren": paren}

    # (저자, 연도; 저자, 연도) 괄호 인용
    for m in _PAREN_RE.finditer(text):
        for part in m.group(1).split(";"):
            part = _LEAD_RE.sub("", part.strip())
            pm = _PART_RE.match(part)
            if not pm:
                continue
            auth = pm.group("auth").strip(" ,")
            if re.search(r"[\d=<>%]", auth) or len(auth) > 120:
                continue
            add(_names(auth), pm.group("year"), f"{auth}, {pm.group('year')}",
                m.start(), m.end(), True)

    # 저자(연도) 서술형 인용
    for m in _NARR_RE.finditer(text):
        back = text[max(0, m.start() - 90): m.start()]
        year = m.group("year")
        lm = _LATIN_TAIL_RE.search(back)
        if lm:
            names = _names(lm.group(1))
            # 'However, Kim' 처럼 앞에 붙은 일반 단어는 _STOP으로 걸러진다
            add(names, year, f"{', '.join(names)} ({year})", m.start(), m.end(), False)
            continue
        ko = _KO_ETAL_RE.sub("", back)
        km = _KO_RUN_RE.search(ko)
        if not km or len(km.group(1)) > 15:
            continue
        names = [km.group(1)]
        rest = ko[: km.start(1)]
        for _ in range(4):  # '김철수와 이영희(2020)', '김철수, 이영희(2020)'
            pv = _KO_PREV_RE.search(rest)
            if not pv or not pv.group(1):
                break
            names.insert(0, pv.group(1))
            rest = rest[: pv.start()]
        add(names, year, f"{', '.join(names)}({year})", m.start(), m.end(), False)

    return list(found.values())


def _has_name(name, text):
    if not name:
        return -1
    if re.match(r"[A-Za-z]", name):
        m = re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", text, re.I)
        return m.start() if m else -1
    return text.find(name)


def _source_chunks(lib, source):
    rows = [(meta["chunk_id"], doc) for doc, meta in zip(lib.documents, lib.metadata)
            if meta["source"] == source]
    return [doc for _, doc in sorted(rows)]


def find_reference_entry(lib, source, names, year, width=320):
    """내 논문의 참고문헌 목록에서 (첫 저자, 연도)에 해당하는 서지 항목을 찾는다. 없으면 ""."""
    chunks = _source_chunks(lib, source)
    if not chunks or not names:
        return ""
    start, offset = None, 0
    for i in range(len(chunks) - 1, -1, -1):  # 마지막에 나오는 '참고문헌' 제목
        hits = list(_REFS_HEAD_RE.finditer(chunks[i]))
        if hits:
            start, offset = i, hits[-1].end()
            break
    if start is None:
        if len(chunks) < 3:
            return ""
        start = int(len(chunks) * 0.65)
    yr = year[:4]
    best = None
    for i in range(start, len(chunks)):
        chunk = chunks[i][offset:] if i == start else chunks[i]
        pos = 0
        while True:
            p = _has_name(names[0], chunk[pos:])
            if p < 0:
                break
            p += pos
            gap = chunk[p: p + 220].find(yr)
            if gap >= 0 and (best is None or gap < best[0]):
                best = (gap, chunk[p: p + width].strip())
            pos = p + len(names[0])
    return best[1] if best else ""


def library_heads(lib):
    """source → (filename, 첫머리 텍스트)"""
    heads = {}
    for doc, meta in zip(lib.documents, lib.metadata):
        if meta["chunk_id"] == 0:
            heads[meta["source"]] = (meta.get("filename", ""), doc[:1500])
    return heads


def match_original(heads, names, year):
    """프로젝트 라이브러리에서 (첫 저자, 연도)가 첫머리·파일명과 맞는 논문을 찾는다.
    추정 매칭이므로 최종 확인은 Claude가 첫머리를 보고 한다. 없으면 None."""
    if not names:
        return None
    yr = year[:4]
    best = None
    for source, (filename, head) in heads.items():
        zone = f"{filename} {head[:700]}"
        if not re.search(rf"(?<!\d){yr}(?!\d)", f"{filename} {head}"):
            continue
        p = _has_name(names[0], zone)
        if p < 0:
            continue
        if best is None or p < best[0]:
            best = (p, source)
    return best[1] if best else None


def segment(text, target=200, max_len=600, min_len=20, max_segments=12):
    """초안을 검색 질의용 구간으로 나눈다(줄 단위로 묶어 target~max_len자)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    segs, cur = [], ""
    for ln in lines:
        while len(ln) > max_len:
            segs.append(ln[:max_len])
            ln = ln[max_len:]
        if cur and len(cur) + 1 + len(ln) > max_len:
            segs.append(cur)
            cur = ""
        cur = f"{cur} {ln}".strip() if cur else ln
        if len(cur) >= target:
            segs.append(cur)
            cur = ""
    if cur:
        segs.append(cur)
    segs = [s for s in segs if len(s) >= min_len]
    if len(segs) > max_segments:  # 긴 글은 앞부분만이 아니라 전체에서 고르게
        step = len(segs) / max_segments
        segs = [segs[int(i * step)] for i in range(max_segments)]
    return segs or ([text.strip()] if text.strip() else [])


def fused_search(lib, queries, top_k=5, per_source=2):
    """질의별 BM25 결과를 순위 융합(RRF)으로 합쳐 상위 top_k편을 고른다."""
    fused = {}
    for q in queries:
        try:
            hits = lib.search(q, top_k=top_k, per_source=per_source)
        except Exception:
            continue
        for rank, r in enumerate(hits):
            entry = fused.setdefault(r["source"], {"score": 0.0, "best": (rank, r)})
            entry["score"] += 1.0 / (rank + 3)
            if rank < entry["best"][0]:
                entry["best"] = (rank, r)
    out = []
    for e in sorted(fused.values(), key=lambda e: e["score"], reverse=True)[:top_k]:
        r = dict(e["best"][1])
        r["score"] = round(e["score"], 3)
        out.append(r)
    return out


def _clip(text, limit):
    return text if len(text) <= limit else text[:limit] + " (...)"


def _ready(lib):
    return lib is not None and lib.is_ready()


def build_cite_plan(draft, my_lib, proj_lib, top_k=5, max_cited=8):
    """초안에 넣을 인용 후보를 우선순위별로 모은다.
    반환: {"my_hits": 내 논문 관련 대목, "cited": 내 논문에서 인용한 문헌(원문 대조 포함),
           "library": 프로젝트 라이브러리 문헌}"""
    plan = {"my_hits": [], "cited": [], "library": []}
    queries = segment(draft)
    if not queries:
        return plan
    heads = library_heads(proj_lib) if _ready(proj_lib) else {}

    if _ready(my_lib):
        plan["my_hits"] = fused_search(my_lib, queries, top_k=4, per_source=3)
        dtoks = set(tokenize(draft))
        cands = {}
        for hit in plan["my_hits"]:
            for c in extract_citations(hit["text"]):
                c["my_source"] = hit["source"]
                c["rel"] = len(dtoks & set(tokenize(c["context"])))
                key = (c["names"][0].lower(), c["year"])
                if key not in cands or c["rel"] > cands[key]["rel"]:
                    cands[key] = c
        for c in sorted(cands.values(), key=lambda c: c["rel"], reverse=True):
            if c["rel"] < 2:  # 초안과 겹치는 내용이 없는 인용은 제외
                break
            c["ref_entry"] = find_reference_entry(my_lib, c["my_source"], c["names"], c["year"])
            orig = match_original(heads, c["names"], c["year"])
            # 서술형으로 잡힌 후보는 오탐('교육과정(2015)')이 있어 서지·원문 둘 다 없으면 버린다
            if not c["ref_entry"] and not orig and not c["paren"]:
                continue
            c["original"] = orig
            if orig:
                c["original_head"] = heads[orig][1][:700]
                c["original_text"] = _clip(proj_lib.search_in_source(draft, orig, 2), 3000)
            plan["cited"].append(c)
            if len(plan["cited"]) >= max_cited:
                break

    if _ready(proj_lib):
        used = {c["original"] for c in plan["cited"] if c.get("original")}
        by_draft = fused_search(proj_lib, queries, top_k=top_k + len(used), per_source=2)
        gist_q = []
        for hit in plan["my_hits"]:  # 내 논문의 관련 대목 자체를 질의로 → 내 논문 요지와 맞는 문헌
            gist_q.extend(_clip(part, 1500) for part in hit["text"].split("\n(...)\n"))
        gist = {r["source"] for r in fused_search(proj_lib, gist_q, top_k=top_k + len(used))} if gist_q else set()
        rows = []
        for r in by_draft:
            if r["source"] in used:
                continue
            rows.append({"source": r["source"], "text": _clip(r["text"], 3500),
                         "head": heads.get(r["source"], ("", ""))[1][:700],
                         "score": r["score"], "gist": r["source"] in gist})
        rows.sort(key=lambda r: (r["gist"], r["score"]), reverse=True)
        plan["library"] = rows[:top_k]
    return plan


def plan_is_empty(plan, external=None):
    return not (plan["cited"] or plan["library"] or external)


TAG_VERIFIED = "내 논문 인용 · 원문 확인"
TAG_UNVERIFIED = "내 논문 인용 · 원문 미보유"
TAG_LIBRARY = "프로젝트 라이브러리"
TAG_EXTERNAL = "외부 검색"


def _materials(plan, external=None):
    external = external or []
    blocks = []

    if plan["cited"]:
        lines = ["[1순위 — 내가 내 논문에서 인용했던 문헌]",
                 "아래는 초안과 관련된 내 논문 대목에서 내가 직접 인용했던 문헌입니다."]
        for i, c in enumerate(plan["cited"], 1):
            item = [f"<내논문인용 번호=\"A{i}\" 인용표기=\"{c['label']}\" 내논문=\"{c['my_source']}\">",
                    f"[내 논문에서 이 문헌을 인용한 문맥]\n{c['context']}"]
            if c.get("ref_entry"):
                item.append(f"[내 논문 참고문헌 목록에서 찾은 서지(자동 추출 — 다음 항목이 섞여 있을 수 있음)]\n{c['ref_entry']}")
            if c.get("original"):
                item.append(f"[원문 후보 — 프로젝트 라이브러리 파일 \"{c['original']}\"]\n"
                            f"(첫머리)\n{c['original_head']}\n(초안과 관련된 원문 내용)\n{c['original_text']}")
            else:
                item.append("[원문] 프로젝트 라이브러리에 없음")
            item.append("</내논문인용>")
            lines.append("\n".join(item))
        blocks.append("\n\n".join(lines))

    if plan["library"]:
        lines = ["[2순위 — 프로젝트 참고문헌 라이브러리]",
                 "이 프로젝트를 위해 업로드한 논문에서 초안과 관련해 찾은 내용입니다. "
                 "내논문요지부합=\"예\"는 내 논문의 관련 대목과도 내용이 맞는 문헌입니다."]
        for i, r in enumerate(plan["library"], 1):
            lines.append(f"<라이브러리 번호=\"B{i}\" 파일=\"{r['source']}\" 내논문요지부합=\"{'예' if r['gist'] else '아니오'}\">\n"
                         f"(첫머리 — 서지 확인용)\n{r['head']}\n(관련 내용)\n{r['text']}\n</라이브러리>")
        blocks.append("\n\n".join(lines))

    if external:
        lines = ["[3순위 — 외부 검색 결과(초록)]"]
        for i, r in enumerate(external, 1):
            lines.append(f"<외부 번호=\"C{i}\" 출처=\"{r['source']}\">\n{r['text']}\n</외부>")
        blocks.append("\n\n".join(lines))

    return "\n\n".join(blocks)


def build_cite_prompt(draft, plan, external=None, style_section=""):
    materials = _materials(plan, external)
    return f"""다음 [초안 텍스트]에서 인용이 필요한 주장·사실을 찾아, 아래 자료만을 근거로 인용을 삽입해주세요.
{style_section}
[초안 텍스트]
{draft}

{materials}

작업 지침:
1. 우선순위: 같은 주장을 뒷받침할 자료가 여럿이면 1순위(내가 내 논문에서 인용했던 문헌)를 먼저 쓰고, 그다음 2순위 중 내논문요지부합="예"인 문헌, 그다음 나머지 2순위, 마지막으로 3순위를 쓰세요. 우선순위가 낮은 자료도 주장을 실제로 뒷받침하면 함께 묶어 인용할 수 있습니다.
2. 1순위 문헌에 [원문 후보]가 있으면, 먼저 그 첫머리의 저자·연도가 인용표기와 실제로 일치하는지 확인하세요.
   - 일치하면 원문 내용을 근거로 인용하고 구분을 "{TAG_VERIFIED}"로 표시하세요. 원문 내용이 초안의 주장을 뒷받침하지 않으면 인용하지 마세요.
   - 일치하지 않거나 원문이 라이브러리에 없으면, 내 논문에서 그 문헌을 인용한 문맥과 초안의 주장이 같은 내용일 때만 인용하고 구분을 "{TAG_UNVERIFIED}"로 표시하세요. (일치하지 않은 원문 후보 파일이 초안과 관련 있으면 2순위 자료처럼 따로 인용해도 됩니다.)
3. 2순위·3순위 문헌은 제공된 내용이 초안의 주장을 실제로 뒷받침할 때만 인용하세요. 구분은 각각 "{TAG_LIBRARY}", "{TAG_EXTERNAL}"입니다.
4. 위 자료에 없는 저자·연도·문헌을 절대 지어내지 마세요. 내 논문 자체는 인용 대상이 아닙니다(인용 문헌을 찾기 위한 자료일 뿐). 뒷받침할 자료가 없는 주장에는 인용을 넣지 말고 문장 뒤에 "[근거 자료 없음]"으로 표시하세요.
5. 인용은 APA식 (저자, 연도)로 넣으세요. 저자·연도는 서지·첫머리에서 확인된 대로 쓰고, 확인할 수 없으면 파일 이름을 그대로 쓰세요. 초안의 문장·숫자·기호는 인용 삽입에 필요한 만큼만 고치세요.

출력 형식(이 순서와 제목을 지키세요):
### 인용이 삽입된 텍스트
(수정된 전체 텍스트)

### 참고문헌
실제 인용한 문헌만 APA 형식으로 나열하고, 항목마다 끝에 구분과 출처를 붙이세요. 예:
- Kim, J. (2020). 제목. 학술지. — 【{TAG_VERIFIED}】 내 논문 「파일명」에서 인용 → 원문: 라이브러리 「파일명」
- 이영희 (2019). 제목. 학술지. — 【{TAG_UNVERIFIED}】 내 논문 「파일명」에서 인용 (원문 PDF를 라이브러리에 올리면 원문 대조 가능)
- Park, S. (2021). 제목. — 【{TAG_LIBRARY}】 라이브러리 「파일명」

### 인용 삽입 내역
| 삽입 위치(문장 앞부분) | 인용 | 구분 | 근거(원문 또는 내 논문의 어느 내용인지) |
"""


def build_suggest_prompt(text, plan, external=None):
    """글쓰기 교정용: 글을 고치지 않고, 어디에 어떤 인용을 추가하면 좋을지 정리해 제시하게 한다."""
    materials = _materials(plan, external)
    return f"""아래 [검토할 글]을 읽고, 인용을 추가하면 좋을 곳을 찾아 정리해주세요. 글 자체는 고쳐 쓰지 말고 제안만 하세요.

[검토할 글]
{text}

{materials}

판단 규칙:
1. 인용 후보는 위 자료에 있는 문헌만 쓰세요. 자료에 없는 저자·연도·문헌을 절대 지어내지 마세요. 내 논문 자체는 인용 대상이 아닙니다.
2. 우선순위: 1순위(내가 내 논문에서 인용했던 문헌) → 2순위 중 내논문요지부합="예" → 나머지 2순위 → 3순위.
3. 1순위 문헌에 [원문 후보]가 있으면 첫머리의 저자·연도가 인용표기와 일치하는지 확인하세요. 일치하고 원문 내용이 그 문장을 뒷받침하면 구분을 "{TAG_VERIFIED}", 원문이 없거나 일치하지 않으면 내 논문의 인용 문맥과 같은 내용일 때만 제안하고 구분을 "{TAG_UNVERIFIED}"로 쓰세요. 2순위는 "{TAG_LIBRARY}", 3순위는 "{TAG_EXTERNAL}".
4. 자료가 문장의 주장을 실제로 뒷받침할 때만 제안하세요. 뒷받침하는지 확인할 수 없는 문헌을 '보강 후보'처럼 덧붙이지 마세요. 이미 인용이 달린 문장은 더 적합한 문헌이 있을 때만 '보강'으로 제안하세요.

출력 형식(이 순서와 제목을 지키세요):
### 한눈에 보기
- 인용 추가 제안 N곳 (내 논문 인용 · 원문 확인 n / 내 논문 인용 · 원문 미보유 n / 프로젝트 라이브러리 n / 외부 검색 n)
- 근거 자료가 없는 주장 N곳

### 인용 추가 제안
글에 나오는 순서대로, 제안마다 아래 형식으로:
**N. "해당 문장의 앞부분 20~40자…"**
- 추가할 인용: (저자, 연도) — 【구분】
- 근거: 원문(또는 내 논문의 인용 문맥)의 어떤 내용이 이 문장을 뒷받침하는지 한두 문장
- 출처: 내 논문 「파일명」에서 인용 → 원문: 라이브러리 「파일명」 / 라이브러리 「파일명」 등
- 삽입 예시: 인용을 넣은 문장 한 줄

### 근거 자료가 없는 주장
인용이 필요해 보이지만 위 자료로는 뒷받침할 수 없는 문장과, 어떤 종류의 문헌을 찾아 올리면 좋을지 한 줄씩. 없으면 "없음".

### 참고문헌에 추가할 항목
제안한 문헌을 APA 형식으로 나열하고 끝에 【구분】을 붙이세요. 서지가 확인되지 않으면 파일 이름을 그대로 쓰세요.
"""
