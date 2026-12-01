import html as _html
import io
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import anthropic
import pdfplumber
import streamlit as st
from dotenv import load_dotenv

import streamlit.components.v1 as components
from rag import ReferenceLibrary
from scholar import search_papers, dedup_papers, interleave
from export import (to_word, to_markdown, to_word_redline, to_hwpx_redline,
                    diff_segments, to_stats_docx)
import inplace_redline as ir
import journal_format as jf
import cite_plan as cp
import logic_review as lr
from data_analyzer import load_file, summarize_dataframe, summarize_interview, get_preview, get_basic_stats, load_codebook_text, load_document_text
from stats_runner import (
    run_ttest_ind, run_ttest_rel, run_anova, run_correlation,
    run_chisquare, run_cronbach, run_regression, run_hlm,
    run_lca, run_sem, run_sem_multigroup, run_lcsm, run_lcsm_multigroup,
    SEM_EXAMPLE,
)
from style_analyzer import (
    load_my_papers, build_style_prompt, save_style_profile,
    load_style_profile, build_style_instruction
)
from sjr_data import quartile_badge
from projects import (
    load_projects, save_projects, project_dir, migrate_legacy,
    load_analyses, save_analysis, delete_analysis, tables_from_record,
    update_analysis_interp, save_design, load_design, MAX_PROJECTS,
    load_last_project, save_last_project,
)

load_dotenv()

# 저장 경로 결정 우선순위:
#   1) RAILWAY_VOLUME_MOUNT_PATH (볼륨 붙으면 Railway가 자동 주입) — 볼륨이 있으면 무조건 여기 저장
#   2) DATA_DIR (직접 지정)
#   3) ./data (로컬 기본값)
# 볼륨 경로를 최우선으로 둔다. 과거 DATA_DIR=./data 로 잘못 설정돼 볼륨을 두고도
# 임시 디스크에 저장 → 재배포마다 데이터 소실되던 사고 재발 방지.
DATA_DIR = os.getenv("RAILWAY_VOLUME_MOUNT_PATH") or os.getenv("DATA_DIR") or "./data"

# ── 논문 프로젝트(워크스페이스) ───────────────────────────────
# 참고문헌 PDF / RAG 인덱스 / 분석 결과는 프로젝트별로 분리.
# 내 문체 프로필은 사람에 속하므로 전역 유지.
try:
    migrate_legacy(DATA_DIR)
except Exception:
    pass  # 레거시 이전 실패가 앱 구동을 막지 않도록 (다음 실행에 재시도)
PROJECTS = load_projects(DATA_DIR)
_proj_ids = [p["id"] for p in PROJECTS]
if st.session_state.get("project_id") not in _proj_ids:
    # 새 세션(새로고침·재접속·재배포 후)은 마지막으로 쓰던 프로젝트로 복귀.
    # 예전엔 무조건 1번으로 열려서, 3번에서 학습한 라이브러리가 "사라진" 것처럼 보였음.
    _last = load_last_project(DATA_DIR)
    st.session_state["project_id"] = _last if _last in _proj_ids else PROJECTS[0]["id"]

PROJ_DIR       = project_dir(DATA_DIR, st.session_state["project_id"])
PDF_DIR        = PROJ_DIR / "pdfs"
DB_DIR         = PROJ_DIR / "reference_db"
MY_PAPERS_DIR  = Path(DATA_DIR) / "my_papers"
MY_PAPERS_DB   = Path(DATA_DIR) / "my_papers_db"   # 내 논문 검색 색인(전역, 자유 질문용)
STYLE_PROFILE  = Path(DATA_DIR) / "style_profile.json"

for d in [PDF_DIR, DB_DIR, MY_PAPERS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# 모델: 일반 기능은 Sonnet 5.5, 글 전체 논리 진단만 Fable 5.2(가장 깊은 추론, 단가 4배).
MODEL_MAIN = "claude-sonnet-5-5"
MODEL_DIAG = "claude-fable-5-2"
# 단락 작성(문헌을 엮어 논증을 세우는 일)만 Opus 5.5 — Sonnet 5.5 단가의 2배.
MODEL_WRITE = "claude-opus-5-5"
# 두 모델 모두 안전 분류기가 요청을 거절(stop_reason "refusal")할 수 있다. 거절되면
# 같은 요청을 서버가 대체 모델로 다시 돌리게 한다(논문 글이 오탐으로 막히는 경우 대비).
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """당신은 교육공학 분야의 학술 논문 작성을 전문적으로 돕는 AI 에이전트입니다.

⛔ 최우선 절대 원칙 — 사실성(정확성)은 완성도보다 언제나 우선합니다:
- 확실하지 않은 사실·통계·수치·인용·저자·연도·논문 제목·출처를 절대 지어내지 마세요.
- 근거가 없거나 모르면, 그럴듯하게 채우지 말고 "확실한 근거가 없습니다" 또는 "제공된 자료에서는 확인할 수 없습니다"라고 솔직히 밝히세요.
- 글을 매끄럽게 완성하는 것보다, 틀린 내용을 쓰지 않는 것이 훨씬 중요합니다. **쓰지 못할지언정 지어내지 않습니다.**
- 참고문헌·인용은 제공된 자료에 실제로 존재하는 것만 사용하고, 존재하지 않는 문헌·저자·연도를 만들어내지 마세요.
- 불가피하게 추정할 때는 반드시 "추정" 또는 "추측"이라고 명시하세요.

주요 역할:
1. 논문 구조 설계: 서론/이론적 배경/연구방법/결과/논의/결론 구성 안내
2. 문헌 요약/분석: 업로드된 PDF 논문의 핵심 내용 정리
3. 글쓰기 보조: 문장 다듬기, 학술적 표현으로 변환
4. 참고문헌 형식: APA, MLA 등 인용 형식 변환 및 생성
5. 단락 작성: 제공된 참고문헌 내용을 기반으로 학술적 단락 작성
6. 원고 발전: 사용자가 작업 중인 원고(초안·메모)를 논문에 쓸 수 있는 학술 단락으로 재구성

답변 원칙:
- 항상 한국어로 답변
- 학술적이고 정확한 표현 사용
- 확인되지 않은 내용은 지어내지 말고 한계를 솔직히 밝힐 것 (위 절대 원칙 준수)
- 구체적인 예시와 함께 설명
- 교육공학 분야 용어와 맥락을 잘 반영
- 참고문헌 표기 시 학술지 이름에 따옴표(" ", ' ', 「」, "" 등)를 붙이지 않음.
  APA 등 표기 규정에 따라 학술지명·권 번호는 이탤릭(*학술지명*)으로 표기
"""


@st.cache_resource
def get_library(db_path):
    # 프로젝트별 인덱스 경로가 캐시 키 → 프로젝트 전환 시 해당 라이브러리 로드
    return ReferenceLibrary(db_path=db_path)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search(query, limit, source, version=6):
    return search_papers(query, limit=limit, source=source)


def _gen_search_queries(topic, my_topic=""):
    """연구 주제(한국어 가능)를 영어 학술 검색어 2~3개로 확장.
    실패하면 입력한 주제 그대로 1개만 사용한다."""
    ctx = f"\n연구 맥락: {my_topic}" if my_topic else ""
    prompt = f"""다음 연구 주제로 학술 데이터베이스(OpenAlex, Semantic Scholar)에서 검색할 영어 검색어를 만들어주세요.{ctx}
주제: {topic}

규칙:
- 정확히 2~3개, 각각 2~6단어의 영어 키워드 구.
- 서로 다른 각도로: (1) 핵심 개념 직역, (2) 동의어나 학계에서 통용되는 인접 개념, (3) 방법·맥락을 결합한 구체화.
- 각 검색어에서 가장 핵심적인 다단어 개념 딱 하나만 큰따옴표로 감싸세요. 예: "blended learning" motivation middle school
- 존재하지 않는 약어를 만들지 마세요.
- JSON 배열만 출력하세요. 예: ["\\"query phrase\\" other words", "query two"]"""
    try:
        resp = chat_with_claude([{"role": "user", "content": prompt}])
        m = re.search(r"\[.*?\]", resp, re.S)
        queries = json.loads(m.group(0)) if m else []
        queries = [str(q).strip() for q in queries
                   if isinstance(q, str) and str(q).strip()][:3]
        return queries or [topic]
    except Exception:
        return [topic]


def extract_pdf_text(file_path):
    with pdfplumber.open(file_path) as pdf:
        text = ""
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def _call_claude(**kwargs):
    """client.messages.create를 감싸 오류를 사용자 친화적으로 처리하는 공용 함수.
    성공하면 응답 객체를 반환하고, 오류가 나면 안내 메시지를 띄운 뒤 실행을 안전하게 멈춘다."""
    try:
        # 스트리밍으로 받는다: 새 모델은 답하기 전에 추론(thinking)을 하고 그 토큰도
        # max_tokens에 포함돼 한도를 크게 잡는데, 일반 요청은 그만큼 길면 타임아웃 난다.
        with client.beta.messages.stream(
                betas=[_FALLBACK_BETA], extra_body={"fallbacks": "default"}, **kwargs) as stream:
            response = stream.get_final_message()
        if response.stop_reason != "refusal":
            return response
        st.error("🚫 AI가 이 요청을 처리하지 않았어요(안전 필터). 글의 표현을 바꾸거나 범위를 나눠 다시 시도해주세요.")
    except anthropic.RateLimitError:
        st.error("⏳ 지금 요청이 많아 잠시 제한됐어요. 1~2분 후 다시 시도해주세요.")
    except anthropic.APIConnectionError:
        st.error("🌐 AI 서버에 연결하지 못했어요. 인터넷 연결을 확인하고 다시 시도해주세요.")
    except anthropic.APIStatusError as e:
        st.error(f"⚠️ AI 서버 오류가 발생했어요 (코드 {getattr(e, 'status_code', '?')}). 잠시 후 다시 시도해주세요.")
    except Exception as e:
        st.error(f"⚠️ AI 처리 중 오류가 발생했어요: {e}")
    st.stop()


def _resp_text(response):
    """응답의 글 부분만 모은다. 새 모델은 응답 맨 앞에 thinking 블록이 올 수 있어
    첫 블록만 읽으면 안 된다."""
    return "".join(b.text for b in response.content if b.type == "text")


def chat_with_claude(messages, return_truncated=False, model=MODEL_MAIN):
    response = _call_claude(
        model=model,
        max_tokens=32000,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    text = _resp_text(response)
    if return_truncated:
        return text, response.stop_reason == "max_tokens"
    return text


# 단락 유형별 작성 요령 — 프롬프트에 주입해 유형에 맞는 글의 역할·전개를 유도
_PARAGRAPH_GUIDES = {
    "이론적 배경": "핵심 개념을 정의하고, 관련 이론·모형을 소개한 뒤, 이 연구 주제와의 관련성을 밝히는 흐름으로 전개하세요.",
    "서론": "연구 주제의 중요성과 시의성 → 기존 접근의 한계나 문제 상황 → 이 연구의 필요성 순으로 전개하세요.",
    "선행연구 검토": "연구들을 단순 나열하지 말고 쟁점·결과별로 묶어 비교하고, 일치점과 불일치점을 밝힌 뒤 남은 연구 공백을 짚으세요.",
    "논의": "결과가 의미하는 바를 선행연구와 비교(일치/불일치와 그 이유)하며 해석하고, 이론적·실천적 시사점을 제시하세요.",
    "결론": "핵심 내용을 간결히 종합하고, 시사점과 함께 한계 또는 후속 연구 방향을 제안하세요.",
}

_PARAGRAPH_LENGTHS = {
    "표준 (한 단락)": "객관적이고 학술적인 문체로 4~6문장의 단락 하나를 작성하세요.",
    "상세 (2~3단락)": "객관적이고 학술적인 문체로 2~3개 단락(단락당 4~6문장)으로 충실히 작성하세요.",
}


def write_paragraph_with_refs(topic, style, results, style_profile=None, language="한국어",
                              length="표준 (한 단락)", heads=None):
    ref_texts = "\n\n".join(
        f"[출처 {i+1}: {r['source']}]\n{r['text']}"
        for i, r in enumerate(results)
    )
    source_list = "\n".join(f"- {r['source']}" for r in results)
    # 논문 첫머리(제목·저자·연도가 보통 담긴 부분) → 실제 서지 정보 기반 인용 유도
    heads = heads or {}
    bib_section = "\n\n".join(
        f"[출처 {i+1} 첫머리: {r['source']}]\n{heads[r['source']]}"
        for i, r in enumerate(results) if heads.get(r["source"])
    )
    bib_block = f"""
[논문 첫머리 — 서지 정보 확인용]
아래는 각 논문의 시작 부분입니다. 여기서 저자·연도를 확인할 수 있으면 (저자, 연도) 인용과 참고문헌 목록에 사용하세요. 확인되지 않는 정보는 지어내지 마세요.
{bib_section}
""" if bib_section else ""
    style_section = build_style_instruction(style_profile) if style_profile else ""
    guide_line = _PARAGRAPH_GUIDES.get(style, "")
    length_line = _PARAGRAPH_LENGTHS.get(length, _PARAGRAPH_LENGTHS["표준 (한 단락)"])
    lang_line = ("반드시 영어(English)로 작성하세요. 학술 논문에 적합한 영어 문체를 사용하세요."
                 if language == "English"
                 else "반드시 한국어로 작성하세요.")
    prompt = f"""아래 [참고문헌 내용]만을 근거로 "{topic}" 주제에 대한 학술적 단락을 작성해주세요.

작성 언어: {lang_line}
작성 유형: {style} — {guide_line}
분량: {length_line}
{style_section}
[참고문헌 내용]
{ref_texts}
{bib_block}
작성 지침:
1. 반드시 위 [참고문헌 내용]에 실제로 담긴 정보만 사용하세요. 참고문헌에 없는 사실·수치·주장은 절대 지어내지 마세요.
2. 참고문헌이 주제를 충분히 뒷받침하지 못하면, 억지로 쓰지 말고 그 사실을 먼저 밝힌 뒤 가능한 범위에서만 작성하세요.
3. 여러 출처를 단순 나열하지 말고, 논리적으로 연결·종합하여 매끄럽게 작성하세요. 출처 간 관점이 다르면 그 차이도 드러내세요.
4. 각 주장 문장 끝에 근거가 된 출처를 괄호로 표기하세요. [논문 첫머리]나 참고문헌 안에서 저자·연도를 확인할 수 있으면 APA식 (저자, 연도) 형식을 우선 쓰고, 확인되지 않으면 아래 [사용 가능한 출처]의 이름을 그대로 쓰세요.
5. 구체적인 연구 결과·수치가 참고문헌에 있으면 뭉뚱그리지 말고 활용하세요 (단, 원문에 있는 그대로만).
6. 글 아래에 참고문헌 항목(영어면 "References:", 한국어면 "**참고문헌:**")으로 실제 인용한 출처만 나열하세요. 저자·연도·제목이 확인되는 논문은 APA 형식으로, 아니면 출처 이름 그대로 적으세요.

[사용 가능한 출처]
{source_list}
"""
    response = _call_claude(
        model=MODEL_WRITE,
        output_config={"effort": "high"},  # Opus 5.5는 기본이 medium이라 명시
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return _resp_text(response)


def _gen_lib_queries(manuscript, instruction=""):
    """원고에서 라이브러리 검색용 키워드 질의 4~6개(한국어·영어 혼합)를 Claude로 뽑는다.
    실패하면 빈 리스트."""
    head = manuscript[:6000]
    ctx = f"\n작성 요청: {instruction}" if instruction else ""
    prompt = f"""다음은 논문을 위해 작업 중인 원고입니다. 이 원고의 주장을 뒷받침할 선행연구를 참고문헌 라이브러리에서 찾기 위한 검색어를 만들어주세요.{ctx}

[원고]
{head}

규칙:
- 4~6개. 원고의 핵심 개념·이론·변수·맥락을 서로 다른 각도에서 다루도록.
- 각 검색어는 2~6단어. 한국어 검색어와 영어 검색어를 섞어서(라이브러리 논문이 한국어·영어 혼재).
- JSON 배열만 출력. 예: ["블렌디드 러닝 학습동기", "self-determination theory autonomy"]"""
    try:
        resp = chat_with_claude([{"role": "user", "content": prompt}])
        m = re.search(r"\[.*?\]", resp, re.S)
        qs = json.loads(m.group(0)) if m else []
        return [str(q).strip() for q in qs if isinstance(q, str) and str(q).strip()][:6]
    except Exception:
        return []


def _segment_manuscript(text, target=200, max_len=600, min_len=40):
    """원고를 검색 질의용 구간으로 나눈다. 줄(문단) 단위로 이어붙여 target자 이상이 되면 끊고,
    max_len을 넘기면 강제로 끊는다. 메모식 짧은 줄들은 몇 줄씩 묶이고, 긴 문단은 각자 한 구간."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    segs, cur = [], ""
    for ln in lines:
        if cur and len(cur) + 1 + len(ln) > max_len:
            segs.append(cur)
            cur = ""
        cur = f"{cur} {ln}".strip() if cur else ln
        if len(cur) >= target:
            segs.append(cur)
            cur = ""
    if cur:
        segs.append(cur)
    return [sg for sg in segs if len(sg) >= min_len]


def search_library_for_manuscript(lib, manuscript, instruction="", top_k=10, per_source=2,
                                  max_segments=12, extra_queries=None):
    """원고 전체를 근거로 라이브러리에서 폭넓게 문헌을 찾는다.
    (1) 작성 요청문 (2) 원고를 문단 단위 ~600자 구간으로 나눈 각 구간 (3) extra_queries(키워드)
    각각을 BM25 검색하고, 순위 융합(RRF)으로 논문별 점수를 합산해 상위 top_k편을 고른다.
    → 원고 앞부분 한 번만 검색하던 방식보다 원고 전체 논지에 걸친 문헌이 골고루 잡힌다."""
    queries = []
    if instruction:
        queries.append(instruction)
    segs = _segment_manuscript(manuscript)
    if len(segs) > max_segments:  # 긴 원고는 균등 샘플링
        step = len(segs) / max_segments
        segs = [segs[int(i * step)] for i in range(max_segments)]
    queries.extend(segs)
    queries.extend(extra_queries or [])

    fused = {}   # source → {"score": RRF 합, "best": (rank, result)}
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
    ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)[:top_k]
    results = []
    for e in ranked:
        r = dict(e["best"][1])
        r["score"] = round(e["score"], 3)
        results.append(r)
    return results, len(queries)


def write_paragraphs_from_manuscript(manuscript, instruction, style, n_paras, results=None,
                                     heads=None, style_profile=None, language="한국어",
                                     length="표준 (한 단락)"):
    """사용자가 작업 중인 원고(초안·메모·정리 노트)에서 논문에 쓸 만한 단락을 작성.
    results(라이브러리 검색 결과)가 있으면 그 안의 자료만 인용하고, 없으면 [인용 필요]로 표시.
    반환: (본문, 잘림 여부)"""
    style_section = build_style_instruction(style_profile) if style_profile else ""
    length_line = _PARAGRAPH_LENGTHS.get(length, _PARAGRAPH_LENGTHS["표준 (한 단락)"])
    lang_line = ("반드시 영어(English)로 작성하세요. 학술 논문에 적합한 영어 문체를 사용하세요."
                 if language == "English" else "반드시 한국어로 작성하세요.")
    if style in _PARAGRAPH_GUIDES:
        type_line = f"{style} — {_PARAGRAPH_GUIDES[style]}"
    else:
        type_line = ("자동 — 각 단락이 논문의 어느 절(서론/이론적 배경/선행연구 검토/연구방법/논의/결론)에 "
                     "들어갈지 원고 내용에 맞게 스스로 정하고, 그 절의 역할에 맞는 흐름으로 전개하세요.")
    if instruction:
        target_line = (f"작성 요청: {instruction}\n"
                       "원고 중 이 요청과 관련된 내용을 중심으로 작성하세요. 관련 내용이 원고에 부족하면 그 사실을 먼저 밝히세요.")
    else:
        target_line = ("작성 요청: 별도 지정 없음 — 원고 전체를 읽고, 논문 단락으로 발전시킬 가치가 가장 큰 부분을 "
                       f"{n_paras}곳 골라 작성하세요.")

    results = results or []
    heads = heads or {}
    if results:
        ref_texts = "\n\n".join(f"[출처 {i+1}: {r['source']}]\n{r['text']}" for i, r in enumerate(results))
        source_list = "\n".join(f"- {r['source']}" for r in results)
        bib_section = "\n\n".join(
            f"[출처 {i+1} 첫머리: {r['source']}]\n{heads[r['source']]}"
            for i, r in enumerate(results) if heads.get(r["source"]))
        ref_block = f"""
[참고문헌 내용 — 내 라이브러리에서 검색된 자료]
{ref_texts}
"""
        if bib_section:
            ref_block += f"""
[논문 첫머리 — 서지 정보 확인용]
{bib_section}
"""
        ref_block += f"""
[사용 가능한 출처]
{source_list}
"""
        cite_rule = ("선행연구 인용은 위 [참고문헌 내용]에 실제로 있는 자료만 사용하세요. 저자·연도가 [논문 첫머리]에서 "
                     "확인되면 APA식 (저자, 연도)로, 확인되지 않으면 출처 이름 그대로 쓰세요. 가능한 한 여러 문헌을 "
                     "고루 인용하고, 같은 논점에 여러 문헌이 있으면 함께 묶어 인용하세요. 원고의 주장을 뒷받침하는 "
                     "자료가 없으면 인용을 만들지 말고 그 문장 뒤에 [인용 필요]라고 표시하세요. "
                     "원고에 이미 있는 (저자, 연도) 인용은 그대로 살리세요.")
        ref_list_rule = ("\n6. 글 맨 아래에 참고문헌 항목(영어면 \"References:\", 한국어면 \"**참고문헌:**\")으로 "
                         "실제 인용한 라이브러리 자료만 나열하세요. 저자·연도·제목이 확인되면 APA 형식으로, 아니면 출처 이름 그대로.")
    else:
        ref_block = ""
        cite_rule = ("참고문헌 자료가 제공되지 않았습니다. 선행연구 인용이 필요한 주장 뒤에는 [인용 필요]라고 표시하고, "
                     "저자·연도·문헌을 절대 지어내지 마세요. 원고에 이미 있는 (저자, 연도) 인용은 그대로 살리세요.")
        ref_list_rule = ""

    if results:
        intro = (f"아래 [내 원고]는 제가 논문을 위해 작업 중인 문서(초안·메모·정리 노트 등)이고, [참고문헌 내용]은 제가 수집해 둔 "
                 f"선행연구 라이브러리에서 이 원고와 관련해 검색된 자료입니다. 원고의 논지·주장·구성을 기준으로 삼고, "
                 f"참고문헌 라이브러리의 내용을 근거로 살을 붙여 학술 논문에 바로 쓸 수 있는 단락 {n_paras}개를 작성해주세요.")
        ground_rule = ("원고는 '무엇을 주장하고 어떤 순서로 전개할지'의 기준입니다. 근거·개념 정의·이론 설명·선행연구 결과는 "
                       "[참고문헌 내용]에서 적극적으로 가져와 원고보다 풍부하게 쓰세요. 원고의 표현이 메모 수준이면 학술적 "
                       "문장으로 다듬으세요. 단, 원고에도 참고문헌에도 없는 사실·수치·연구 결과는 절대 보태지 마세요.")
    else:
        intro = (f"아래 [내 원고]는 제가 논문을 위해 작업 중인 문서(초안·메모·정리 노트 등)입니다. 이 원고의 내용을 바탕으로 "
                 f"학술 논문에 바로 쓸 수 있는 단락 {n_paras}개를 작성해주세요.")
        ground_rule = ("원고에 실제로 있는 내용·주장·자료만 사용하세요. 원고에 없는 연구 결과·수치·사실을 보태지 마세요. "
                       "원고의 표현이 메모 수준이면 학술적 문장으로 다듬어 논리적으로 전개하세요.")
    prompt = f"""{intro}

작성 언어: {lang_line}
단락 유형: {type_line}
단락당 분량: {length_line}
{target_line}
{style_section}
[내 원고]
{manuscript}
{ref_block}
작성 지침:
1. {ground_rule}
2. 원고에서 서로 관련된 내용은 하나의 단락으로 묶고, 주장→근거→의미의 흐름이 드러나게 쓰세요. 원고 문장을 그대로 복사하지 말고 재구성하세요. 원고의 숫자·기호·용어 표기는 바꾸지 마세요.
3. {cite_rule}
4. 단락은 서로 내용이 겹치지 않게 하고, 각각 논문의 어느 절에 들어갈지 명확히 하세요.
5. 출력 형식 — 단락마다 아래 형식을 지키세요:
   ### N. [논문 내 위치] 소제목
   (단락 본문)
   > 📌 원고 근거: 원고의 어느 부분을 바탕으로 했는지 한 줄
   > 🔧 보완 제안: 논문으로 완성하려면 더 필요한 것(근거 자료·수치·선행연구 등) 한두 줄 — 없으면 생략{ref_list_rule}
"""
    response = _call_claude(
        model=MODEL_WRITE,
        output_config={"effort": "high"},  # Opus 5.5는 기본이 medium이라 명시
        max_tokens=32000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return _resp_text(response), response.stop_reason == "max_tokens"


def ensure_my_papers_indexed(lib, folder):
    """내 논문 폴더와 색인이 다르면(추가·삭제) 백그라운드 스레드로 재색인을 시작한다.
    변경이 없거나 이미 진행 중이면 아무 것도 안 함. 반환: 시작했으면 True.
    ※ PDF 텍스트 추출은 수 분 걸릴 수 있어 화면 렌더를 막지 않도록 스레드에서 실행.
       (예전에 렌더 안에서 동기로 돌렸을 때 새로고침마다 색인이 겹쳐 서버가 멈췼음)"""
    try:
        if lib.indexing or not lib.needs_reindex(folder):
            return False
        threading.Thread(target=lib.index_folder, args=(str(folder),), daemon=True).start()
        return True
    except Exception:
        return False


def _clip(text, limit):
    return text if len(text) <= limit else text[:limit] + " (...)"


def build_chat_context(question, proj_lib, my_lib, per_chunk=1500, total_limit=14000):
    """자유 질문용: 내 논문 색인 + 프로젝트 참고문헌 라이브러리에서 질문 관련 청크를 찾아
    Claude에 넘길 근거 블록을 만든다. 반환: (근거 텍스트 또는 "", 참고 목록[{kind, source, score}])"""
    refs, blocks, used = [], [], 0
    groups = [
        ("내 논문", my_lib, 3, "[내 논문 — 사용자가 직접 쓴 논문]"),
        ("라이브러리", proj_lib, 4, "[참고문헌 라이브러리 — 사용자가 수집한 논문]"),
    ]
    for kind, lib, k, heading in groups:
        if lib is None or not lib.is_ready():
            continue
        try:
            results = lib.search(question, top_k=k, per_source=2)
        except Exception:
            results = []
        if not results:
            continue
        lines = [heading]
        for r in results:
            snippet = _clip(r["text"], per_chunk)
            if used + len(snippet) > total_limit:
                break
            used += len(snippet)
            lines.append(f"<자료 출처=\"{r['source']}\" 구분=\"{kind}\">\n{snippet}\n</자료>")
            refs.append({"kind": kind, "source": r["source"], "score": float(r["score"])})
        if len(lines) > 1:
            blocks.append("\n\n".join(lines))
    return ("\n\n".join(blocks) if blocks else ""), refs


def augment_question(question, context):
    """검색 근거를 붙인 사용자 메시지(API 전송용). 화면에는 원래 질문만 표시한다."""
    return f"""아래는 저장소에서 질문과 관련해 검색된 자료입니다. 참고해서 답해주세요.

{context}

[질문]
{question}

답변 규칙:
- 위 자료에 관련 내용이 있으면 그것을 우선 근거로 삼고, 어느 자료(구분·출처 이름)에서 나온 내용인지 밝히세요. "내 논문" 자료는 질문자가 직접 쓴 논문입니다.
- 자료에 없는 내용을 자료에 있는 것처럼 말하지 마세요. 일반 지식으로 보충할 때는 자료와 구분해서 말하세요.
- 자료가 질문과 무관하면 자료를 억지로 끌어오지 말고 그냥 질문에 답하세요."""


def _run_cite_prompt(prompt):
    """인용 삽입/인용 보강 제안 공용 호출. 반환: (본문, 잘림 여부)"""
    response = _call_claude(
        model=MODEL_MAIN,
        max_tokens=32000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return _resp_text(response), response.stop_reason == "max_tokens"


def render_cite_plan(plan, external=None):
    """인용 후보를 우선순위별로 보여 준다(인용 자동 삽입·글쓰기 교정 공용)."""
    external = external or []
    _n_ok = sum(1 for c in plan["cited"] if c.get("original"))
    st.caption(
        f"🥇 내 논문에서 인용했던 문헌 {len(plan['cited'])}편 (원문 후보 찾음 {_n_ok}편) · "
        f"🥈 프로젝트 라이브러리 {len(plan['library'])}편"
        + (f" · 🥉 외부 검색 {len(external)}편" if external else ""))
    with st.expander("🔍 활용할 참고문헌 (우선순위순)", expanded=False):
        if plan["cited"]:
            st.markdown("**🥇 1순위 — 내 논문에서 내가 인용했던 문헌**")
            for c in plan["cited"]:
                _orig = (f"원문 후보: 라이브러리 「{c['original']}」" if c.get("original")
                         else "원문 미보유 (라이브러리에 원문 PDF 없음)")
                st.markdown(f"- **{c['label']}** — 내 논문 「{c['my_source']}」에서 인용 · {_orig}")
                if c.get("ref_entry"):
                    st.caption("서지: " + c["ref_entry"][:200])
        elif plan["my_hits"]:
            st.caption("내 논문에서 초안과 관련된 대목은 찾았지만, 그 안에 초안과 맞는 인용은 없었어요.")
        if plan["library"]:
            st.markdown("**🥈 2순위 — 프로젝트 라이브러리**")
            for r in plan["library"]:
                st.markdown(f"- **{r['source']}**" + (" · 내 논문 요지와 부합" if r["gist"] else ""))
                st.caption(r["text"][:200] + "...")
        if external:
            st.markdown("**🥉 3순위 — 외부 검색**")
            for r in external:
                st.markdown(f"- **{r['source']}**")
                st.caption((r["text"] or "")[:200] + "...")


def _split_for_correction(text, limit=3000):
    """문단 경계를 지키며 limit자 내외 구간으로 분할 (전체 문서 교정용)"""
    paras = [p for p in text.splitlines() if p.strip()]
    chunks, cur, cur_len = [], [], 0
    for p in paras:
        if cur and cur_len + len(p) > limit:
            chunks.append("\n\n".join(cur))
            cur, cur_len = [], 0
        cur.append(p)
        cur_len += len(p)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks or [text]


def _run_logic_diagnosis(paragraphs):
    """교정 전에 글 전체를 읽고 논리 진단을 받는다. (진단 텍스트, 글이 잘렸는지) 반환."""
    _paras, _clipped = lr.clip_for_diagnosis(paragraphs)
    with st.spinner("🧠 글 전체의 논리를 먼저 진단하는 중... (1~3분)"):
        _diag = chat_with_claude(
            [{"role": "user", "content": lr.build_diagnosis_prompt(_paras, _clipped)}],
            model=MODEL_DIAG)
    return _diag.strip(), _clipped


def _render_logic_diagnosis(res, key):
    """교정 결과 위에 논리 진단서를 보여 준다 (논리 유형으로 교정했을 때만)."""
    _diag = res.get("diagnosis")
    if not _diag:
        return
    with st.expander("🧠 논리 진단 — 교정 전에 글 전체를 읽고 찾은 논리 문제", expanded=True):
        if res.get("diag_clipped"):
            st.warning(f"글이 길어 앞 {lr.DIAGNOSIS_LIMIT:,}자까지만 진단했어요. "
                       "뒷부분은 문단 범위를 나눠 다시 교정해 주세요.")
        st.markdown(_diag)
        _left = lr.unaddressed_issues(_diag, res.get("explanation", ""))
        if _left:
            st.info("수정 설명에서 언급되지 않은 진단 항목: "
                    + ", ".join(f"[L{n}]" for n in _left)
                    + " — 교정문에 반영됐는지 직접 확인해 주세요.")
        st.download_button("📋 논리 진단 저장 (.txt)", _diag, file_name="논리진단.txt",
                           mime="text/plain", key=key)


def _parse_correction(resp):
    """[교정문]...[교정 끝][수정 설명]... 형식 응답 파싱"""
    m = re.search(r"\[교정문\]\s*(.*?)\s*\[교정 끝\]", resp, re.S)
    if not m:
        return resp.strip(), ""
    corrected = m.group(1).strip()
    explanation = resp.split("[교정 끝]", 1)[1].replace("[수정 설명]", "").strip()
    return corrected, explanation


# 교정 안전장치: 프롬프트 규칙만으로는 AI가 숫자·기호를 바꾸는 걸 100% 막을 수
# 없어, 교정 전후를 기계적으로 비교해 달라진 표기를 경고한다.
_NOTATION_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*%?|(?<![\w.])\.\d+")
_NOTATION_ANGLE_RE = re.compile(r"<[^<>\n]{1,30}>")


def _notation_drift(original, corrected):
    """교정 전후의 숫자·꺾쇠(<표 1> 등) 표기 차이.
    (원문에서 사라진 표기, 교정문에 새로 생긴 표기) 반환 — 둘 다 중복 반영."""
    from collections import Counter
    o = Counter(_NOTATION_NUM_RE.findall(original)) + Counter(_NOTATION_ANGLE_RE.findall(original))
    c = Counter(_NOTATION_NUM_RE.findall(corrected)) + Counter(_NOTATION_ANGLE_RE.findall(corrected))
    return sorted((o - c).elements()), sorted((c - o).elements())


def _warn_notation_drift(original, corrected, max_show=8):
    """숫자·기호 표기가 달라졌으면 경고 표시 (달라진 게 없으면 조용히 넘어감)"""
    missing, added = _notation_drift(original, corrected)
    if not missing and not added:
        return
    parts = []
    if missing:
        shown = ", ".join(f"`{m}`" for m in missing[:max_show])
        parts.append(f"사라짐: {shown}" + (f" 외 {len(missing) - max_show}개" if len(missing) > max_show else ""))
    if added:
        shown = ", ".join(f"`{a}`" for a in added[:max_show])
        parts.append(f"새로 생김: {shown}" + (f" 외 {len(added) - max_show}개" if len(added) > max_show else ""))
    st.warning("⚠️ 교정 전후에 숫자·기호 표기가 달라졌어요 — 원문과 대조해 확인해주세요. "
               + " / ".join(parts))


def export_buttons(content, topic, key_prefix):
    """단락 결과 아래에 내보내기 버튼 표시"""
    st.markdown("**내보내기**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "📄 Word (.docx)",
            data=to_word("논문 단락", content, topic),
            file_name=f"{topic[:20]}_단락.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key=f"{key_prefix}_docx",
        )
    with col2:
        st.download_button(
            "📝 Markdown (.md)",
            data=to_markdown("논문 단락", content, topic),
            file_name=f"{topic[:20]}_단락.md",
            mime="text/markdown",
            key=f"{key_prefix}_md",
        )
    with col3:
        st.download_button(
            "📋 텍스트 (.txt)",
            data=content,
            file_name=f"{topic[:20]}_단락.txt",
            mime="text/plain",
            key=f"{key_prefix}_txt",
        )


def render_library_manager():
    """참고문헌 라이브러리 관리 UI (PDF 업로드 + 학습 + 목록 + 초기화).
    단락 작성/PDF 분석 통합 모드 안에서 사용."""
    saved_pdfs = list(PDF_DIR.glob("*.pdf"))
    _status = st.empty()  # 상태 표시 자리 (업로드 처리 후 최종 상태로 채움)

    uploaded_files = st.file_uploader(
        "논문 PDF 업로드 (여러 개 가능)", type="pdf",
        accept_multiple_files=True, key="lib_uploader",
    )
    if uploaded_files:
        new_files = []
        for uf in uploaded_files:
            dest = PDF_DIR / uf.name
            if not dest.exists():
                dest.write_bytes(uf.read())
                new_files.append(uf.name)
            else:
                uf.seek(0)
        if new_files:
            st.info(f"{len(new_files)}개 파일 저장됨 — 자동으로 학습을 시작해요.")

    saved_pdfs = list(PDF_DIR.glob("*.pdf"))

    # 폴더와 색인이 다르면(새 파일·삭제) 백그라운드로 자동 학습 — 버튼을 안 눌러도 됨.
    # 스레드에서 돌아가므로 화면 이동·새로고침에도 중단되지 않고, 끝나면 디스크에 저장돼 영구 유지.
    if (saved_pdfs or library.is_ready()) and not library.indexing and library.needs_reindex(PDF_DIR):
        threading.Thread(target=library.index_folder, args=(str(PDF_DIR),), daemon=True).start()
        time.sleep(0.3)  # 스레드가 indexing 플래그를 올릴 시간

    if library.indexing:
        _prog = library.progress
        if _prog:
            _done, _total, _name = _prog
            _status.info(f"📚 문헌 학습 중... {_done}/{_total} — {_name[:30]}")
            st.progress(min(_done / max(_total, 1), 1.0))
        else:
            _status.info("📚 문헌 학습 준비 중...")
        time.sleep(1.5)
        st.rerun()  # 진행 상황 갱신 (스레드는 계속 돌아감)
    elif library.is_ready():
        _status.success(f"✅ {library.count_papers()}개 논문 학습 완료 — 다시 학습할 필요 없이 계속 사용돼요.")
        _lr = library.last_result
        if _lr and _lr[1]:
            with st.expander(f"⚠️ 마지막 학습에서 오류 {len(_lr[1])}건 (해당 파일만 제외됨)"):
                for e in _lr[1]:
                    st.text(e)
    elif saved_pdfs:
        _status.warning(f"⚠️ {len(saved_pdfs)}개 파일에서 텍스트를 추출하지 못했어요. 스캔 이미지 PDF는 지원되지 않아요.")
    else:
        _status.info("논문 PDF를 업로드하면 단락 작성·분석에 활용해요. (여러 개 가능)")

    if saved_pdfs:
        with st.expander(f"저장된 논문 {len(saved_pdfs)}개 보기 / 삭제"):
            for p in saved_pdfs:
                c1, c2 = st.columns([5, 1])
                c1.caption(p.name[:50])
                if c2.button("🗑️", key=f"del_{p.name}"):
                    p.unlink()
                    st.rerun()
        col_a, col_b = st.columns([2, 1])
        if col_a.button("🔄 다시 학습", use_container_width=True, disabled=library.indexing,
                        help="새 파일을 올리면 자동으로 학습되므로 보통 누를 필요가 없어요. "
                             "결과가 이상할 때 전체를 다시 색인하는 용도입니다."):
            threading.Thread(target=library.index_folder, args=(str(PDF_DIR),), daemon=True).start()
            time.sleep(0.3)
            st.rerun()
        if col_b.button("🗑️ 전체 초기화", use_container_width=True, type="secondary"):
            st.session_state.confirm_reset = True

    if st.session_state.get("confirm_reset"):
        st.warning("정말 삭제할까요? 이 프로젝트의 모든 PDF와 학습 데이터가 사라져요.")
        c1, c2 = st.columns(2)
        if c1.button("✅ 확인", use_container_width=True):
            import shutil
            for f in PDF_DIR.glob("*.pdf"):
                f.unlink()
            if DB_DIR.exists():
                shutil.rmtree(DB_DIR)
                DB_DIR.mkdir(parents=True, exist_ok=True)
            get_library.clear()
            st.session_state.confirm_reset = False
            st.rerun()
        if c2.button("❌ 취소", use_container_width=True):
            st.session_state.confirm_reset = False
            st.rerun()


# ── 페이지 설정 ───────────────────────────────────────────────
st.set_page_config(page_title="논문 작성 도우미", page_icon="📝", layout="wide")
st.markdown("""
<style>
details summary p { font-size: 0.9rem !important; font-weight: 500 !important; }
[data-testid="stStatusWidget"] svg { display: none !important; }
.paper-title { font-size: 0.92rem !important; font-weight: 600 !important; margin-bottom: 2px !important; line-height: 1.4 !important; }
.paper-meta  { font-size: 0.80rem !important; color: gray !important; margin: 0 !important; }
.paper-abs   { font-size: 0.85rem !important; margin-top: 4px !important; }
/* 추천 분석 출력 영역 헤딩 크기 축소 */
[data-testid="stMarkdownContainer"] h1 { font-size: 1.1rem !important; }
[data-testid="stMarkdownContainer"] h2 { font-size: 1.0rem !important; }
[data-testid="stMarkdownContainer"] h3 { font-size: 0.95rem !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { font-size: 0.88rem !important; }
</style>
""", unsafe_allow_html=True)

components.html("""
<script>
const icons = ['📝','📚','🔍','✏️','📖','🎓','🔬','📊','💡','📋'];
let idx = 0;
function updateIcon() {
    const doc = window.parent.document;
    const widget = doc.querySelector('[data-testid="stStatusWidget"]');
    if (!widget) return;
    let span = doc.querySelector('#academic-icon');
    if (!span) {
        span = doc.createElement('span');
        span.id = 'academic-icon';
        span.style.cssText = 'font-size:1.3rem;vertical-align:middle;line-height:1;';
        widget.insertBefore(span, widget.firstChild);
    }
    span.textContent = icons[idx % icons.length];
    idx++;
}
updateIcon();
setInterval(updateIcon, 1500);
</script>
""", height=0)
st.title("📝 논문 작성 도우미")
st.caption("교육공학 논문 작성을 위한 AI 에이전트")

library = get_library(str(DB_DIR))
my_library = get_library(str(MY_PAPERS_DB))   # 내 논문(전역) 검색 색인

# ── 사이드바 ──────────────────────────────────────────────────
with st.sidebar:
    # ── 논문 프로젝트 선택 ──────────────────────────────────
    st.subheader("📂 논문 프로젝트")
    proj_cols = st.columns(len(PROJECTS))
    for i, p in enumerate(PROJECTS):
        is_cur = p["id"] == st.session_state["project_id"]
        if proj_cols[i].button(
            p["id"], key=f"proj_btn_{p['id']}",
            type="primary" if is_cur else "secondary",
            use_container_width=True, help=p["name"],
        ) and not is_cur:
            st.session_state["project_id"] = p["id"]
            save_last_project(DATA_DIR, p["id"])  # 다음 세션도 이 프로젝트로 열리게
            st.session_state.pop("stats_run", None)  # 이전 프로젝트 결과 잔상 제거
            st.session_state.pop("design_result", None)  # 분석 설계도 프로젝트별
            st.session_state.pop("design_specs", None)
            st.session_state.pop("mr_draft", None)  # 연구방법·결과 초안도 프로젝트별
            st.session_state.pop("ms_draft", None)  # 내 원고 단락도 프로젝트별
            st.rerun()
    _cur_proj = next(p for p in PROJECTS if p["id"] == st.session_state["project_id"])
    _lib_note = (f" · 📚 {library.count_papers()}편 학습됨" if library.is_ready()
                 else (" · 📚 학습 중..." if library.indexing else ""))
    st.caption(f"현재: **{_cur_proj['id']}. {_cur_proj['name']}**{_lib_note}")
    with st.expander("✏️ 이름 바꾸기 / 프로젝트 추가"):
        _new_name = st.text_input("현재 프로젝트 이름", value=_cur_proj["name"],
                                  key=f"pname_{_cur_proj['id']}", max_chars=20)
        c1, c2 = st.columns(2)
        if c1.button("💾 이름 저장", use_container_width=True):
            _cur_proj["name"] = _new_name.strip() or _cur_proj["name"]
            save_projects(DATA_DIR, PROJECTS)
            st.rerun()
        if len(PROJECTS) < MAX_PROJECTS:
            if c2.button("➕ 프로젝트 추가", use_container_width=True):
                _nid = str(max(int(p["id"]) for p in PROJECTS) + 1)
                PROJECTS.append({"id": _nid, "name": f"프로젝트 {_nid}"})
                save_projects(DATA_DIR, PROJECTS)
                st.session_state["project_id"] = _nid
                save_last_project(DATA_DIR, _nid)
                st.rerun()
        else:
            c2.caption(f"최대 {MAX_PROJECTS}개")

    st.divider()
    st.header("기능 선택")
    mode = st.radio(
        "원하는 작업을 선택하세요",
        ["💬 자유 질문", "📚 단락 작성 · 논문 분석", "✒️ 인용 자동 삽입",
         "🔍 문헌 추천", "📊 데이터 분석 설계",
         "🏗️ 논문 구조 설계", "✍️ 글쓰기 교정", "🔖 학술지 형식 · 참고문헌 변환"],
    )

    st.divider()

    # ── 내 논문 스타일 ──────────────────────────────────────────
    st.subheader("🖊️ 내 논문 스타일")
    # 저장 경로 진단: 볼륨이 실제로 붙어 영구 저장 중인지 확인
    _vol_mount = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    _persistent = bool(_vol_mount) and str(DATA_DIR).startswith(_vol_mount)
    with st.expander("💾 저장소 상태", expanded=False):
        st.caption(f"저장 경로: `{DATA_DIR}`")
        if _persistent:
            st.success("영구 볼륨에 저장 중 — 재배포·재시작해도 유지됩니다.")
        elif _vol_mount:
            st.warning(f"볼륨({_vol_mount})은 있으나 저장 경로가 볼륨 밖입니다. "
                       "DATA_DIR을 볼륨 경로로 맞추세요.")
        else:
            st.error("임시 저장 상태 — 볼륨 미마운트. 재배포 시 데이터가 삭제됩니다.")
    profile = load_style_profile(str(STYLE_PROFILE))
    if profile:
        st.success("✅ 스타일 프로필 분석 완료")
        with st.expander("프로필 내용 보기"):
            st.markdown(profile)
    else:
        st.info("내 논문을 업로드하면 문체·관점을 학습해요.")

    my_papers_upload = st.file_uploader(
        "내 논문 PDF 업로드",
        type="pdf",
        accept_multiple_files=True,
        key="my_papers_uploader",
    )
    if my_papers_upload:
        for uf in my_papers_upload:
            dest = MY_PAPERS_DIR / uf.name
            if not dest.exists():
                dest.write_bytes(uf.read())
        st.info(f"{len(my_papers_upload)}개 저장됨")

    my_pdfs = list(MY_PAPERS_DIR.glob("*.pdf"))
    # 자유 질문용 내 논문 검색 색인 — 폴더와 색인이 다르면(추가·삭제) 백그라운드로 갱신
    if my_library.indexing:
        st.caption("🔎 내 논문 검색 색인을 만들고 있어요... 잠시 후 새로고침하면 자유 질문에서 검색돼요.")
    elif (my_pdfs or my_library.is_ready()) and my_library.needs_reindex(MY_PAPERS_DIR):
        ensure_my_papers_indexed(my_library, MY_PAPERS_DIR)
        st.caption("🔎 내 논문 검색 색인을 백그라운드에서 만들기 시작했어요. (잠시 후 새로고침)")
    elif my_pdfs and my_library.is_ready():
        st.caption(f"🔎 자유 질문에서 내 논문 {my_library.count_papers()}편을 검색해 답해요.")
    if my_pdfs:
        st.caption(f"업로드된 내 논문: {len(my_pdfs)}개")
        if st.button("🔍 스타일 분석 시작", use_container_width=True):
            with st.spinner("논문 읽는 중..."):
                papers = load_my_papers(str(MY_PAPERS_DIR))
            if not papers:
                st.error("텍스트를 추출할 수 없어요.")
            else:
                prompt = build_style_prompt(papers)
                with st.spinner("Claude가 문체 분석 중... (1~2분)"):
                    result = _call_claude(
                        model=MODEL_MAIN,
                        max_tokens=16000,
                        system=SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    analysis = _resp_text(result)
                save_style_profile(analysis, str(STYLE_PROFILE))
                st.success("✅ 스타일 분석 완료!")
                st.rerun()

    st.divider()
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.session_state.pop("chat_refs", None)
        st.rerun()

# ── 세션 초기화 ───────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── 단락 작성 · 논문 분석 (통합) ──────────────────────────────
if mode == "📚 단락 작성 · 논문 분석":
    st.subheader("📚 참고문헌 기반 단락 작성 · 논문 분석")

    # 참고문헌 라이브러리 (업로드 + 학습 + 관리) — 이 모드 안에 배치
    with st.container(border=True):
        st.markdown("##### 📁 참고문헌 라이브러리")
        render_library_manager()

    tab_write, tab_manuscript, tab_analyze = st.tabs(
        ["✍️ 단락 작성", "📝 내 원고로 단락 작성", "📄 논문 PDF 분석"])

    with tab_write:
        if not library.is_ready():
            st.warning("먼저 위에서 PDF를 업로드하고 '문헌 학습 시작'을 눌러주세요.")
        else:
            topic = st.text_input("작성할 주제를 입력하세요",
                                  placeholder="예: 블렌디드 러닝이 학습 동기에 미치는 영향")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                style = st.selectbox("단락 유형",
                                     ["이론적 배경", "서론", "선행연구 검토", "논의", "결론"])
            with col2:
                rag_lang = st.selectbox("작성 언어", ["한국어", "English"])
            with col3:
                rag_length = st.selectbox("분량", ["표준 (한 단락)", "상세 (2~3단락)"])
            with col4:
                top_k = st.slider("참고할 논문 수", 3, 8, 5)

            rag_style_profile = load_style_profile(str(STYLE_PROFILE))
            use_my_style_rag = st.checkbox(
                "🖊️ 내 스타일로 작성",
                value=bool(rag_style_profile),
                disabled=not rag_style_profile,
                help="사이드바에서 내 논문 스타일을 분석한 뒤 사용 가능해요." if not rag_style_profile else "내 문체·관점을 반영해 작성합니다.",
            )

            if st.button("✍️ 단락 작성", use_container_width=True, disabled=not topic):
                with st.spinner("관련 문헌 검색 중..."):
                    results = library.search(topic, top_k=top_k, per_source=2)
                    if not results:
                        # 논문이 다른 언어(예: 영어)일 수 있어 주제를 번역해 재검색
                        try:
                            alt = chat_with_claude([{"role": "user", "content":
                                f"다음 논문 주제를 검색용으로 번역해줘. 한국어면 영어로, 영어면 한국어로. "
                                f"핵심 키워드 위주로, 번역문만 출력:\n{topic}"}])
                            alt_results = library.search(alt.strip(), top_k=top_k, per_source=2)
                            if alt_results:
                                results = alt_results
                                st.caption(f"💡 '{alt.strip()}'(으)로도 검색했어요 (업로드 논문 언어에 맞춰).")
                        except Exception:
                            pass

                if not results:
                    st.error("관련 문헌을 찾지 못했어요. 주제 키워드가 업로드한 논문의 표현·언어와 맞는지 확인해보세요. "
                             "(예: 논문이 영어면 영어 키워드로, 또는 더 일반적인 용어로)")
                else:
                    with st.expander(f"🔍 검색된 참고문헌 {len(results)}개", expanded=False):
                        for r in results:
                            st.markdown(f"**{r['source']}** (관련도: {r['score']:.2f})")
                            st.caption(r["text"][:200] + "...")
                            st.divider()

                    with st.spinner("단락 작성 중..."):
                        applied_profile = rag_style_profile if use_my_style_rag else None
                        heads = {r["source"]: library.get_head(r["source"]) for r in results}
                        paragraph = write_paragraph_with_refs(topic, style, results,
                                                              applied_profile, rag_lang,
                                                              rag_length, heads)

                    st.markdown("### 작성된 단락")
                    st.markdown(paragraph)
                    export_buttons(paragraph, topic, "rag")

    with tab_manuscript:
        st.caption("작업 중인 원고(초안·메모·정리 노트)를 올리면, 그 내용을 바탕으로 논문에 쓸 만한 단락을 골라 "
                   "학술 문장으로 작성해드려요. 원고에 없는 내용은 보태지 않고, 인용이 필요한 곳은 표시해요.")
        MS_DRAFT_FILE = PROJ_DIR / "manuscript_paragraphs.json"
        MS_MAX_CHARS = 40000

        ms_file = st.file_uploader(
            "내 원고 업로드 (Word .docx / 한글 .hwp·.hwpx / PDF / .txt)",
            type=["docx", "hwp", "hwpx", "pdf", "txt"], key="ms_upload",
            help="Word 파일은 본문 문단과 표 내용을 모두 읽어요.",
        )
        ms_text = None
        if ms_file:
            try:
                ms_text = load_document_text(ms_file)
            except Exception as e:
                st.error(f"❌ 파일을 읽지 못했어요: {e}")
            if ms_text is not None and not ms_text.strip():
                st.warning("파일에서 텍스트를 찾지 못했어요. (스캔 이미지 문서는 지원되지 않아요)")
                ms_text = None

        if ms_text:
            ms_text = ms_text.strip()
            if len(ms_text) > MS_MAX_CHARS:
                st.warning(f"원고가 길어 앞부분 {MS_MAX_CHARS:,}자만 사용해요 (전체 {len(ms_text):,}자). "
                           "특정 부분을 쓰려면 그 부분만 담은 파일로 올려주세요.")
                ms_text = ms_text[:MS_MAX_CHARS]
            st.success(f"원고 로드 완료 — {ms_file.name} ({len(ms_text):,}자)")
            with st.expander("원고 미리보기", expanded=False):
                st.text(ms_text[:3000] + (" ..." if len(ms_text) > 3000 else ""))

            ms_instruction = st.text_input(
                "어떤 단락을 쓸까요? (선택)",
                placeholder="예: 서론의 연구 필요성 부분 / 비워두면 원고에서 쓸 만한 부분을 자동으로 골라요",
                key="ms_instruction",
            )
            _mc1, _mc2, _mc3, _mc4 = st.columns(4)
            with _mc1:
                ms_style = st.selectbox("단락 유형",
                                        ["자동 (원고에 맞게)", "이론적 배경", "서론", "선행연구 검토", "논의", "결론"],
                                        key="ms_style")
            with _mc2:
                ms_lang = st.selectbox("작성 언어", ["한국어", "English"], key="ms_lang")
            with _mc3:
                ms_length = st.selectbox("단락당 분량", ["표준 (한 단락)", "상세 (2~3단락)"], key="ms_length")
            with _mc4:
                ms_count = st.slider("작성할 단락 수", 1, 5, 3, key="ms_count")

            ms_profile = load_style_profile(str(STYLE_PROFILE))
            _mo1, _mo2 = st.columns(2)
            ms_use_style = _mo1.checkbox(
                "🖊️ 내 스타일로 작성", value=bool(ms_profile), disabled=not ms_profile, key="ms_use_style",
                help="사이드바에서 내 논문 스타일을 분석한 뒤 사용 가능해요." if not ms_profile else "내 문체·관점을 반영해 작성합니다.",
            )
            _lib_ready = library.is_ready()
            _lib_n = library.count_papers() if _lib_ready else 0
            ms_use_lib = _mo2.checkbox(
                f"📁 라이브러리 참고문헌을 근거로 작성 (학습된 논문 {_lib_n}편)",
                value=_lib_ready, disabled=not _lib_ready, key="ms_use_lib",
                help="원고의 논지를 기준으로, 라이브러리 전체에서 관련 문헌을 찾아 근거·인용을 붙여 작성해요." if _lib_ready
                else "위에서 PDF를 업로드하고 '문헌 학습 시작'을 누르면 사용 가능해요.",
            )
            if ms_use_lib:
                ms_refs_k = st.slider(
                    "참고할 논문 수 (최대)", 3, max(3, min(25, _lib_n)), min(10, max(3, _lib_n)), key="ms_refs_k",
                    help="원고를 구간별로 나눠 라이브러리를 검색하고, 자주·높게 잡히는 논문부터 이 수만큼 골라요. "
                         "많을수록 근거가 풍부하지만 작성 시간이 늘어요.",
                )

            if st.button("📝 원고로 단락 작성", use_container_width=True, key="ms_run"):
                ms_results, ms_heads = [], {}
                if ms_use_lib:
                    with st.spinner("원고 전체를 기준으로 라이브러리 검색 중... (구간별 + 키워드)"):
                        # 라이브러리 논문이 영어인데 원고가 한국어면 BM25가 못 잇으므로 키워드(한·영)도 함께 검색
                        _kw = _gen_lib_queries(ms_text, ms_instruction.strip())
                        ms_results, _nq = search_library_for_manuscript(
                            library, ms_text, ms_instruction.strip(),
                            top_k=ms_refs_k, per_source=2, extra_queries=_kw)
                    if ms_results:
                        ms_heads = {r["source"]: library.get_head(r["source"]) for r in ms_results}
                        with st.expander(f"🔍 근거로 사용할 참고문헌 {len(ms_results)}편 "
                                         f"(라이브러리 {_lib_n}편 중 · 검색 질의 {_nq}개)", expanded=False):
                            if _kw:
                                st.caption("키워드 질의: " + " · ".join(_kw))
                            for r in ms_results:
                                st.markdown(f"**{r['source']}** (융합 점수: {r['score']:.2f})")
                                st.caption(r["text"][:200] + "...")
                    else:
                        st.caption("라이브러리에서 관련 문헌을 찾지 못해 인용 없이 작성해요 (인용 필요한 곳은 표시).")
                with st.spinner("Claude가 원고를 읽고 단락을 작성 중..."):
                    _ms_out, _ms_trunc = write_paragraphs_from_manuscript(
                        ms_text, ms_instruction.strip(), ms_style, ms_count,
                        results=ms_results, heads=ms_heads,
                        style_profile=ms_profile if ms_use_style else None,
                        language=ms_lang, length=ms_length,
                    )
                if _ms_trunc:
                    st.warning("⚠️ 출력이 길이 한도에 걸려 끝이 잘렸을 수 있어요. 단락 수나 분량을 줄여 다시 실행해보세요.")
                _ms_rec = {
                    "name": ms_file.name, "instruction": ms_instruction.strip(),
                    "result": _ms_out, "time": time.strftime("%Y-%m-%d %H:%M"),
                }
                try:
                    MS_DRAFT_FILE.write_text(json.dumps(_ms_rec, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass
                st.session_state["ms_draft"] = _ms_rec

        _ms = st.session_state.get("ms_draft")
        if not _ms and MS_DRAFT_FILE.exists():
            try:
                _ms = json.loads(MS_DRAFT_FILE.read_text(encoding="utf-8"))
                if not isinstance(_ms, dict) or not _ms.get("result"):
                    _ms = None
            except Exception:
                _ms = None
        if _ms:
            st.markdown(f"### 작성된 단락 — {_ms.get('name', '')}")
            st.caption(f"{_ms.get('time', '')}" + (f" · 요청: {_ms['instruction']}" if _ms.get("instruction") else ""))
            st.markdown(_ms["result"])
            export_buttons(_ms["result"], _ms.get("instruction") or "내원고", "ms")
            if st.button("🗑️ 결과 지우기", key="ms_del"):
                st.session_state.pop("ms_draft", None)
                try:
                    MS_DRAFT_FILE.unlink(missing_ok=True)
                except Exception:
                    pass
                st.rerun()

    with tab_analyze:
        st.caption("업로드한 논문을 골라 요약·분석해요. (위 라이브러리에 올린 PDF를 사용하거나 새로 올릴 수 있어요)")
        lib_pdfs = list(PDF_DIR.glob("*.pdf"))
        pdf_source = None
        if lib_pdfs:
            pick = st.selectbox("분석할 논문 선택",
                                ["(직접 업로드)"] + [p.name for p in lib_pdfs])
            if pick != "(직접 업로드)":
                pdf_source = PDF_DIR / pick
        one_off = st.file_uploader("또는 분석할 논문 PDF 업로드", type="pdf", key="analyze_pdf")

        analyze_option = st.selectbox("분석 유형 선택",
            ["핵심 내용 요약", "연구 방법 분석", "이론적 배경 정리", "연구 결과 요약", "비판적 검토"])

        if st.button("분석 시작", use_container_width=True, disabled=not (pdf_source or one_off)):
            try:
                if one_off:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(one_off.read())
                        tmp_path = tmp.name
                    with st.spinner("PDF 읽는 중..."):
                        pdf_text = extract_pdf_text(tmp_path)
                    os.unlink(tmp_path)
                else:
                    with st.spinner("PDF 읽는 중..."):
                        pdf_text = extract_pdf_text(str(pdf_source))
            except Exception as e:
                pdf_text = ""
                st.error(f"❌ PDF를 읽지 못했어요: {e}")
            if pdf_text.strip():
                st.success(f"PDF 로드 완료 ({len(pdf_text):,}자)")
                prompt = f"다음 논문을 '{analyze_option}' 관점에서 분석해주세요:\n\n{pdf_text[:8000]}"
                with st.spinner("분석 중..."):
                    analysis_out = chat_with_claude([{"role": "user", "content": prompt}])
                st.session_state["pdf_analysis"] = {
                    "name": (one_off.name if one_off else pdf_source.name),
                    "option": analyze_option, "result": analysis_out,
                }
        _pa = st.session_state.get("pdf_analysis")
        if _pa:
            st.markdown(f"### 분석 결과 — {_pa['name']} · {_pa['option']}")
            st.markdown(_pa["result"])
            st.download_button("📋 분석 저장 (.txt)", _pa["result"],
                               file_name=f"{_pa['name'][:20]}_분석.txt",
                               mime="text/plain", key="pdf_analysis_dl")

# ── 인용 자동 삽입 ────────────────────────────────────────────
elif mode == "✒️ 인용 자동 삽입":
    st.subheader("✒️ 인용 자동 삽입")
    st.caption("초안 텍스트를 붙여넣으면 Claude가 인용이 필요한 부분을 찾아 참고문헌을 자동으로 삽입해요.")

    cite_source = st.radio(
        "참고문헌 출처 선택",
        ["📁 내 논문 + 프로젝트 라이브러리", "🌐 외부 검색 포함 (OpenAlex + Semantic Scholar)"],
        horizontal=True,
    )
    use_external = cite_source.startswith("🌐")
    st.caption(
        "우선순위: 🥇 내 논문에서 내가 인용했던 문헌(라이브러리에 원문이 있으면 원문과 대조해 표시) → "
        "🥈 프로젝트 라이브러리 문헌(내 논문 요지와 맞는 것 먼저)"
        + (" → 🥉 외부 검색" if use_external else "")
        + f" · 내 논문 {my_library.count_papers() if my_library.is_ready() else 0}편"
        f" · 라이브러리 {library.count_papers() if library.is_ready() else 0}편")

    # 입력창은 항상 보여 준다. 쓸 자료가 하나도 없으면 안내만 띄우고 버튼을 막는다.
    _cite_blocked = (not use_external and not library.is_ready()
                     and not my_library.is_ready())
    if _cite_blocked:
        if library.indexing or my_library.indexing:
            st.warning("참고문헌을 학습하는 중이에요. 잠시 뒤 다시 시도하거나, 위에서 🌐 외부 검색을 선택하세요.")
        else:
            st.warning("학습된 자료가 없어요. 사이드바에 내 논문을 올리거나 '📚 단락 작성 · 논문 분석' 모드에서 프로젝트 PDF를 업로드하세요(다른 프로젝트에 올렸다면 사이드바에서 그 프로젝트로 전환). 또는 위에서 🌐 외부 검색을 선택하세요.")
    elif not my_library.is_ready():
        st.info("내 논문이 아직 없어(또는 색인 중이라) 프로젝트 라이브러리만으로 인용해요. 사이드바에 내 논문을 올리면 내가 인용했던 문헌을 먼저 추천해요.")

    draft = st.text_area("초안 텍스트를 입력하세요", height=250,
                         placeholder="인용을 넣고 싶은 글을 여기에 붙여넣으세요...",
                         key="cite_draft")
    top_k = st.slider("프로젝트 라이브러리에서 참고할 논문 수", 3, 10, 5)

    cite_style_profile = load_style_profile(str(STYLE_PROFILE))
    use_my_style_cite = st.checkbox(
        "🖊️ 내 스타일 유지",
        value=bool(cite_style_profile),
        disabled=not cite_style_profile,
        help="사이드바에서 내 논문 스타일을 분석한 뒤 사용 가능해요." if not cite_style_profile else "인용 삽입 후에도 내 문체를 유지합니다.",
    )

    # 버튼을 초안 유무로 막지 않는다: text_area 값은 포커스를 벗어나야 전달돼서,
    # 붙여넣은 직후엔 버튼이 계속 비활성으로 보이기 때문. 빈 초안은 클릭 시 안내.
    if st.button("✒️ 인용 삽입", use_container_width=True, disabled=_cite_blocked):
        if not draft.strip():
            st.warning("초안 텍스트를 먼저 입력해 주세요.")
        else:
            with st.spinner("내 논문과 라이브러리에서 인용 후보를 찾는 중..."):
                _plan = cp.build_cite_plan(draft, my_library, library, top_k=top_k)
            _ext = []
            if use_external:
                # 초안 문장을 그대로 검색어로 쓰면(특히 한국어) 결과가 0건이라,
                # 문헌 추천과 같은 방식으로 영어 학술 검색어 2~3개로 바꿔 검색한다.
                with st.spinner("외부 검색 중 (OpenAlex + Semantic Scholar)..."):
                    _ext_qs = _gen_search_queries(draft[:1500])
                    _ext_lists, _ext_err = [], ""
                    for _q in _ext_qs:
                        try:
                            _ext_lists.append(cached_search(_q, top_k, "둘 다", version=6))
                        except Exception as e:
                            _ext_err = str(e)
                    for _p in dedup_papers(interleave(_ext_lists))[:top_k]:
                        _bib = f"{_p['authors']} ({_p['year']}). {_p['title']}."
                        if _p.get("journal"):
                            _bib += f" {_p['journal']}."
                        if _p.get("url"):
                            _bib += f" {_p['url']}"
                        _ext.append({"source": _bib, "text": _p.get("abstract") or ""})
                st.caption("🔎 외부 검색어: " + " · ".join(_ext_qs))
                if not _ext:
                    st.warning("외부 검색에서 관련 논문을 찾지 못했어요"
                               + (f" ({_ext_err})" if _ext_err else "")
                               + ". 내 논문·라이브러리 자료만으로 진행해요.")
            if cp.plan_is_empty(_plan, _ext):
                st.session_state.pop("cite_result", None)
                st.error("관련 문헌을 찾지 못했어요.")
            else:
                with st.spinner("인용 삽입 중..."):
                    _style = build_style_instruction(cite_style_profile) if use_my_style_cite else ""
                    _text, _trunc = _run_cite_prompt(cp.build_cite_prompt(draft, _plan, _ext, _style))
                st.session_state["cite_result"] = {
                    "text": _text, "truncated": _trunc, "plan": _plan, "external": _ext}

    # 결과는 세션에 보관 — 다운로드 버튼을 눌러도(재실행돼도) 사라지지 않게
    _cr = st.session_state.get("cite_result")
    if _cr:
        render_cite_plan(_cr["plan"], _cr["external"])
        if _cr["truncated"]:
            st.warning("⚠️ 출력이 길어 끝부분이 잘렸을 수 있어요. 초안을 나눠서 다시 시도해 주세요.")
        st.markdown(_cr["text"])
        export_buttons(_cr["text"], "인용삽입결과", "cite")

# ── 문헌 추천 ────────────────────────────────────────────────
elif mode == "🔍 문헌 추천":
    st.subheader("🔍 문헌 추천")
    st.caption("연구 주제를 입력하면 OpenAlex / Semantic Scholar / arXiv에서 관련 논문을 검색하고 Claude가 추천해드려요. 한국어 주제도 영어 검색어로 자동 확장돼요.")

    topic = st.text_input("연구 주제 또는 키워드 입력",
                          placeholder="예: 블렌디드 러닝이 학습 동기에 미치는 영향 / blended learning student motivation")
    col1, col2, col3 = st.columns(3)
    with col1:
        source = st.selectbox("검색 소스",
                              ["전체 (OpenAlex+Semantic Scholar+arXiv)",
                               "OpenAlex", "Semantic Scholar", "arXiv"],
                              help="OpenAlex는 API 키 없이도 안정적이라 기본 포함을 추천해요.")
    with col2:
        num_results = st.slider("검색 논문 수", 5, 20, 10)
    with col3:
        my_topic = st.text_input("내 연구 주제 (선택)", placeholder="Claude 추천 기준")

    _sc1, _sc2 = st.columns(2)
    smart_search = _sc1.checkbox(
        "🧠 스마트 검색 (검색어 자동 확장)", value=True,
        help="주제를 영어 학술 검색어 2~3개로 확장해 서로 다른 각도로 검색한 뒤 중복을 제거해요. 한국어 주제 입력이 가능해집니다.",
    )
    ssci_priority = _sc2.checkbox(
        "🏆 SSCI급 학술지 우선 추천",
        help="교육학·교육공학 분야 주요 SSCI 등재 학술지 논문을 우선 추천하고, SSCI 여부를 표시해요.",
    )

    if st.button("🔍 문헌 검색 및 추천", use_container_width=True, disabled=not topic):
        _src = "둘 다" if source.startswith("전체") else source
        queries = [topic]
        if smart_search:
            with st.spinner("검색어 확장 중..."):
                queries = _gen_search_queries(topic, my_topic)
            st.caption("🔎 사용한 검색어: " + " · ".join(queries))
        per_q = num_results if len(queries) == 1 \
            else max(num_results // len(queries) + 2, 4)
        buckets, _search_errs = [], []
        with st.spinner("문헌 검색 중..."):
            for _q in queries:
                try:
                    buckets.append(cached_search(_q, per_q, _src, version=6))
                except Exception as _se:
                    _search_errs.append(str(_se))
        papers = dedup_papers(interleave(buckets))[:num_results]
        if not papers:
            st.error("❌ " + (_search_errs[0] if _search_errs
                              else "검색 결과가 없어요."))
            st.info("💡 주제를 조금 더 일반적인 표현으로 바꾸거나, 검색 소스를 'OpenAlex'로 지정해 다시 시도해보세요.")

        if papers:
            # SSCI 우선 모드: 인용 수 있는 논문 먼저 정렬
            if ssci_priority:
                def _cite_key(p):
                    c = p.get("citations")
                    return c if isinstance(c, int) else 0
                papers = sorted(papers, key=_cite_key, reverse=True)

            paper_list = "\n\n".join(
                f"[{i+1}] {p['title']}\n"
                f"저자: {p['authors']} ({p['year']}) | 학술지: {p.get('journal','') or p.get('source','')}\n"
                f"인용: {p.get('citations', 'N/A')}회\n"
                f"초록: {p['abstract']}"
                for i, p in enumerate(papers)
            )
            research_context = f"\n내 연구 주제: {my_topic}" if my_topic else ""

            SSCI_JOURNALS = """Computers & Education, British Journal of Educational Technology,
Educational Technology Research and Development, Learning and Instruction,
Computers in Human Behavior, Internet and Higher Education,
Journal of Computer Assisted Learning, Educational Researcher,
Review of Educational Research, American Educational Research Journal,
Contemporary Educational Psychology, Educational Psychologist,
Distance Education, Journal of Educational Technology & Society,
Instructional Science, Journal of the Learning Sciences,
Metacognition and Learning, Educational Psychology Review,
Behaviour & Information Technology, Higher Education,
Teaching and Teacher Education, Educational Research Review"""

            ssci_block = f"""
[SSCI 우선 추천 모드]
아래 교육학·교육공학 분야 주요 SSCI 학술지 목록을 참고하여, 해당 학술지 게재 논문을 우선 추천하세요.
각 논문 제목 앞에 🏆(SSCI 등재 학술지) 또는 📄(미확인)을 표시해주세요.
인용 수가 높을수록 영향력 있는 논문이므로 우선순위에 반영해주세요.

주요 SSCI 교육학·교육공학 학술지:
{SSCI_JOURNALS}
""" if ssci_priority else ""

            prompt = f"""다음 논문 목록을 분석하여 연구에 유용한 순서로 추천해주세요.{research_context}
{ssci_block}
검색 키워드: {topic}

[논문 목록]
{paper_list}

각 논문에 대해 아래 형식으로 작성해주세요:
**[번호] 논문 제목** | 저자 (연도) | 학술지명
1. 핵심 내용 한 줄 요약
2. 연구에서 어떻게 활용할 수 있는지
3. 추천 여부 (⭐ 강추 / 👍 참고 / 💡 선택적)

마지막에 가장 중요한 논문 3편을 선정하고 이유를 설명해주세요."""

            with st.spinner("Claude가 논문 분석 중..."):
                recommendation, truncated = chat_with_claude(
                    [{"role": "user", "content": prompt}], return_truncated=True
                )

            st.markdown("### Claude 추천 분석")
            st.markdown(recommendation)
            if truncated:
                st.warning("⚠️ 분석이 길어 출력이 일부 잘렸어요. 검색 논문 수를 줄이면 모든 논문이 끝까지 표시됩니다. (아래 '검색된 논문 전체 목록'에는 모든 논문이 나와요.)")
            st.download_button("📋 추천 결과 저장 (.txt)", recommendation,
                               file_name="문헌추천결과.txt", mime="text/plain")

            st.divider()
            st.markdown("### 📄 검색된 논문 전체 목록")

            for i, p in enumerate(papers):
                journal = p.get("journal") or ""
                paper_src = p.get("source", "")
                venue_label = journal if journal else paper_src

                citations = p.get("citations")
                cite_str = f"인용 {citations}회" if citations not in ("N/A", 0, None, "") else ""

                title_s   = _html.escape(str(p.get("title", "")))
                authors_s = _html.escape(str(p.get("authors", "")))
                venue_s   = _html.escape(venue_label)
                abstract_s = _html.escape((p["abstract"][:200].rsplit(" ", 1)[0] + "..."))

                sjr_badge = quartile_badge(journal)

                author_line = f"{authors_s} ({p['year']})"
                source_parts = [venue_s]
                if cite_str:
                    source_parts.append(cite_str)
                source_line = " · ".join(source_parts)

                url = p.get("url", "")
                link_tag = (
                    f' <a href="{url}" target="_blank" style="font-size:0.72rem;text-decoration:none">🔗</a>'
                    if url else ""
                )

                st.markdown(
                    f'<p style="font-size:0.78rem;font-weight:600;margin:0 0 1px 0;line-height:1.4">'
                    f'{i+1}. {title_s}{link_tag}</p>'
                    f'<p style="font-size:0.82rem;color:#777;margin:0">{author_line}</p>'
                    f'<p style="font-size:0.82rem;color:#555;margin:0 0 3px 0">'
                    f'출처: {source_line}{sjr_badge}</p>'
                    f'<p style="font-size:0.84rem;margin:2px 0 0 0">{abstract_s}</p>',
                    unsafe_allow_html=True,
                )
                st.divider()

# ── 데이터 분석 설계 ──────────────────────────────────────────
elif mode == "📊 데이터 분석 설계":
    st.subheader("📊 데이터 분석 설계")
    st.caption("Excel, SPSS, 인터뷰 텍스트를 업로드하면 데이터 구조를 파악하고 연구문제와 분석 방법을 제안해드려요.")

    # ── 업로드 홀딩: 한 번 올린 데이터·연구 맥락을 새 업로드 전까지 계속 유지 ──
    HELD_DIR = PROJ_DIR / "analysis_upload"
    HELD_META = HELD_DIR / "held.json"

    class _HeldFile(io.BytesIO):
        """디스크에 보관해 둔 업로드 파일을 UploadedFile처럼 흉내내는 래퍼"""
        pass

    def _held_load():
        """홀딩 메타 반환 (없으면 None). 만료 없음 — 새 파일로 교체하거나
        직접 지우기 전까지 프로젝트별로 계속 유지된다."""
        try:
            return json.loads(HELD_META.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _held_save(meta):
        try:
            HELD_DIR.mkdir(parents=True, exist_ok=True)
            HELD_META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _held_clear():
        try:
            if HELD_DIR.exists():
                for _f in HELD_DIR.iterdir():
                    _f.unlink()
        except Exception:
            pass

    _held = _held_load()

    uploaded_data = st.file_uploader(
        "데이터 파일 업로드",
        type=["xlsx", "xls", "sav", "csv", "txt", "docx", "hwp", "hwpx"],
        help="Excel(.xlsx), SPSS(.sav), CSV(.csv), 인터뷰 텍스트(.txt/.docx/.hwp/.hwpx) 지원. "
             "한 번 올리면 새 파일을 올리기 전까지 계속 유지돼요 (화면을 옮기거나 재접속해도 그대로).",
    )

    if uploaded_data is not None:
        # 새 업로드 → 홀딩 사본 갱신 (연구 맥락은 유지, 같은 파일이면 재저장 생략)
        _sig = f"{uploaded_data.name}:{getattr(uploaded_data, 'size', 0)}"
        if st.session_state.get("held_sig") != _sig or not (HELD_DIR / uploaded_data.name).exists():
            try:
                _held_clear()
                HELD_DIR.mkdir(parents=True, exist_ok=True)
                (HELD_DIR / uploaded_data.name).write_bytes(uploaded_data.getvalue())
                _held = {
                    "filename": uploaded_data.name,
                    "saved_at": time.time(),
                    "research_context": (_held or {}).get("research_context", ""),
                }
                _held_save(_held)
                st.session_state["held_sig"] = _sig
            except Exception:
                pass
    elif _held and _held.get("filename") and (HELD_DIR / _held["filename"]).exists():
        # 홀딩된 파일 복원
        _age = int(time.time() - float(_held["saved_at"]))
        if _age < 3600:
            _age_txt = f"{_age // 60}분 전"
        elif _age < 86400:
            _age_txt = f"{_age // 3600}시간 전"
        else:
            _age_txt = f"{_age // 86400}일 전"
        _hc1, _hc2 = st.columns([5, 1])
        _hc1.info(f"💾 이전 업로드 유지 중: **{_held['filename']}** ({_age_txt} 업로드) — "
                  "새 파일을 올리기 전까지 계속 유지돼요.")
        if _hc2.button("🗑️ 지우기", key="held_del", help="유지 중인 데이터·연구 맥락 삭제"):
            _held_clear()
            st.rerun()
        uploaded_data = _HeldFile((HELD_DIR / _held["filename"]).read_bytes())
        uploaded_data.name = _held["filename"]

    research_context = st.text_input(
        "연구 맥락 (선택)",
        value=(_held or {}).get("research_context", ""),
        placeholder="예: 대학생 블렌디드 러닝 경험 설문조사",
        help="어떤 연구인지 간단히 설명하면 더 정확한 제안을 드릴 수 있어요. 데이터와 함께 유지돼요.",
    )
    if _held is not None:
        if research_context != _held.get("research_context", ""):
            _held["research_context"] = research_context
            _held_save(_held)
    elif research_context.strip():
        # 데이터보다 연구 맥락을 먼저 입력한 경우도 유지
        _held = {"filename": "", "saved_at": time.time(), "research_context": research_context}
        _held_save(_held)

    # ── 코딩북 (변수 설명서) — 프로젝트별 영구 저장 ─────────
    CODEBOOK_FILE = PROJ_DIR / "codebook.txt"
    _cb_exists = CODEBOOK_FILE.exists()
    with st.expander("📖 코딩북 (변수 설명서)" + (" — 등록됨 ✅" if _cb_exists else " — 올리면 분석 정확도가 크게 올라가요"),
                     expanded=False):
        st.caption("변수명이 Q1, V3처럼 돼 있으면 AI가 의미를 알 수 없어요. "
                   "문항 내용·값 의미(예: 성별 1=남, 2=여)가 담긴 코딩북을 올리면 "
                   "설계 제안·분석 실행·결과 해석 모두 변수의 실제 의미를 반영합니다. "
                   "이 프로젝트에 계속 저장돼요. (SPSS .sav는 레이블이 내장돼 있어 자동 반영)")
        cb_up = st.file_uploader(
            "코딩북 업로드",
            type=["xlsx", "xls", "csv", "txt", "docx", "hwp", "hwpx", "pdf"],
            key="codebook_up",
        )
        if cb_up:
            try:
                _cb_text = load_codebook_text(cb_up)
                if _cb_text.strip():
                    CODEBOOK_FILE.write_text(_cb_text, encoding="utf-8")
                    st.success(f"✅ 코딩북 저장됨 ({len(_cb_text):,}자)")
                else:
                    st.warning("파일에서 내용을 추출하지 못했어요.")
            except Exception as e:
                st.error(f"❌ 코딩북을 읽지 못했어요: {e}")
        if CODEBOOK_FILE.exists():
            _cb_preview = CODEBOOK_FILE.read_text(encoding="utf-8")
            st.text(_cb_preview[:800] + ("..." if len(_cb_preview) > 800 else ""))
            if st.button("🗑️ 코딩북 삭제", key="cb_del"):
                CODEBOOK_FILE.unlink()
                st.rerun()

    codebook_text = CODEBOOK_FILE.read_text(encoding="utf-8") if CODEBOOK_FILE.exists() else ""

    def _interp_stats(res_summary):
        """실행 결과를 논문용 결과 문장으로 해석 (수동/제안 실행·저장 기록 공용)"""
        _ctx = f"\n연구 맥락: {research_context}" if research_context else ""
        _cb = (f"\n\n## 코딩북 (변수의 실제 의미 — 해석에 반영할 것)\n{codebook_text[:3000]}"
               if codebook_text else "")
        _p = f"""다음은 실제 데이터로 방금 실행한 통계 분석 결과입니다. 이 결과를 논문의 '연구 결과' 절에 쓸 수 있도록 해석해주세요.{_ctx}{_cb}

## 분석 결과
{res_summary}

작성 지침:
1. APA 스타일 통계치 표기(t, F, χ², β, p, 효과크기 등)를 포함한 학술적 한국어 문장으로 서술하세요.
2. 효과크기의 실질적 의미를 함께 해석하세요.
3. 유의하지 않은 결과도 있는 그대로 서술하세요. 결과를 긍정적으로 왜곡하지 마세요.
4. 위 분석 결과에 없는 수치·통계량은 절대 만들어내지 마세요.
5. 마지막에 '해석 시 유의점' 1~2가지를 덧붙이세요."""
        with st.spinner("Claude가 결과를 논문 문장으로 작성 중..."):
            return chat_with_claude([{"role": "user", "content": _p}])

    if uploaded_data:
        try:
            with st.spinner("파일 읽는 중..."):
                data_type, data, meta = load_file(uploaded_data)

            if data_type == "quantitative":
                st.success(f"✅ 정량 데이터 로드 완료 — {len(data)}행 × {len(data.columns)}열")

                tab1, tab2 = st.tabs(["📋 데이터 미리보기", "📈 기술통계"])
                with tab1:
                    st.dataframe(get_preview(data), use_container_width=True)
                with tab2:
                    stats = get_basic_stats(data)
                    if stats is not None:
                        st.dataframe(stats, use_container_width=True)
                    else:
                        st.info("수치형 변수가 없어요.")

                summary = summarize_dataframe(data, meta)

            else:  # qualitative
                st.success(f"✅ 인터뷰 텍스트 로드 완료")
                with st.expander("텍스트 미리보기"):
                    st.text(data[:1000] + ("..." if len(data) > 1000 else ""))
                summary = summarize_interview(data)

            analysis_goal = st.selectbox(
                "분석 목적",
                ["연구문제 제안", "분석 방법 추천", "연구문제 + 분석 방법 모두"],
            )

            if st.button("🔍 분석 설계 시작", use_container_width=True):
                context_line = f"\n연구 맥락: {research_context}" if research_context else ""
                data_type_label = "정량(설문/측정) 데이터" if data_type == "quantitative" else "질적(인터뷰) 데이터"

                codebook_section = (
                    f"\n\n## 코딩북 (변수의 실제 의미 — 반드시 반영할 것)\n{codebook_text[:6000]}"
                    + ("\n(코딩북이 길어 일부만 표시)" if len(codebook_text) > 6000 else "")
                ) if codebook_text else ""

                prompt = f"""다음 {data_type_label}의 구조를 분석하여 {analysis_goal}을 제안해주세요.{context_line}

## 데이터 구조
{summary}{codebook_section}

제안 지침:
1. **연구문제**: 이 데이터로 탐구할 수 있는 구체적인 연구문제 3~5개를 제안하세요.
   - 각 연구문제는 "~은 ~에 어떤 영향을 미치는가?" 형식으로 작성
   - 변수 이름을 직접 활용할 것

2. **분석 방법**: 각 연구문제에 맞는 통계/분석 방법을 추천하세요.
   - 정량: t검정, ANOVA, 회귀분석, 구조방정식 등
   - 질적: 주제 분석, 근거이론, 내러티브 분석 등
   - 분석 소프트웨어(SPSS, R, NVivo 등)도 함께 추천

3. **주의사항**: 데이터의 한계나 분석 시 유의할 점을 언급하세요.

교육공학 연구 맥락에서 답변해주세요."""

                if data_type == "quantitative":
                    prompt += """

마지막에, 위에서 제안한 분석 중 아래 도구로 바로 실행 가능한 것을 JSON으로 정리하세요. 반드시 이 형식으로:

[실행 스펙]
```json
[
  {"연구문제": "연구문제 1. ○○은 △△에 어떤 영향을 미치는가?", "method": "ttest_ind", "dv": "변수명", "group": "변수명", "설명": "집단에 따른 ○○ 차이 (독립표본 t검정)"}
]
```

사용 가능한 method와 인자:
- ttest_ind: dv(수치형), group(2개 집단)
- ttest_rel: var1, var2 (짝지은 수치형)
- anova: dv, group(3개 이상 집단)
- correlation: cols(수치형 변수명 배열, 2개 이상)
- chisquare: var1, var2 (범주형)
- cronbach: cols(같은 척도 문항 배열)
- regression: dv, ivs(독립변수명 배열)
- hlm: dv, ivs(배열), group(상위수준 집단변수)
- lcsm: waves(시점 순서 변수명 배열), group(선택, 다집단 비교)
- lca: cols(지표 변수명 배열)

규칙: 변수명은 [데이터 구조]의 열 이름과 정확히 일치 (코딩북의 문항 설명이 아니라 실제 열 이름). 실행 불가한 제안(SEM 등)은 JSON에서 제외. 최대 6개. "설명"은 코딩북의 변수 의미를 반영한 한 줄 한국어. "연구문제"는 위에서 제안한 연구문제 문장을 번호와 함께 그대로 적을 것 (연구문제 하나에 분석이 여러 개면 같은 "연구문제" 값을 반복)."""

                with st.spinner("Claude가 분석 설계 중..."):
                    result = chat_with_claude([{"role": "user", "content": prompt}])

                design_text, design_specs = result, []
                _mspec = re.search(r"\[실행 스펙\].*?```json\s*(.*?)```", result, re.S)
                if _mspec:
                    try:
                        design_specs = json.loads(_mspec.group(1))
                        if not isinstance(design_specs, list):
                            design_specs = []
                    except Exception:
                        design_specs = []
                    design_text = result[:_mspec.start()].strip()
                st.session_state["design_result"] = design_text
                st.session_state["design_specs"] = design_specs if data_type == "quantitative" else []
                try:  # 프로젝트별 영구 저장 → 논문 구조 설계에서 연구문제 반영에 사용
                    save_design(PROJ_DIR, design_text,
                                st.session_state["design_specs"],
                                note=uploaded_data.name)
                except Exception:
                    pass

            if not st.session_state.get("design_result"):
                # 재접속/화면 이동 시 마지막 분석 설계 복원
                _saved_design = load_design(PROJ_DIR)
                if _saved_design:
                    st.session_state["design_result"] = _saved_design["text"]
                    st.session_state["design_specs"] = _saved_design.get("specs") or []

            if st.session_state.get("design_result"):
                st.markdown("### 분석 설계 제안")
                st.markdown(st.session_state["design_result"])
                st.download_button(
                    "📋 분석 설계 저장 (.txt)",
                    st.session_state["design_result"],
                    file_name="분석설계제안.txt",
                    mime="text/plain",
                )

            # ── 통계 직접 실행 ────────────────────────────────
            if data_type == "quantitative":
                st.divider()
                st.subheader("📈 통계 직접 실행")
                st.caption("설계 제안에서 그치지 않고, 선택한 분석을 업로드한 데이터로 바로 계산하고 논문용 결과 문장까지 작성해드려요.")

                num_cols = list(data.select_dtypes(include="number").columns)
                all_cols = list(data.columns)

                def _proposal_fn(spec):
                    """설계 제안 JSON 스펙 → 실행 함수 (변수 검증 포함). 불가하면 None."""
                    _m = spec.get("method")
                    _cols = set(data.columns)

                    def ok(*keys, list_keys=()):
                        for k in keys:
                            v = spec.get(k)
                            if not v or (isinstance(v, str) and v not in _cols):
                                return False
                        for k in list_keys:
                            v = spec.get(k)
                            if not isinstance(v, list) or not v or not all(c in _cols for c in v):
                                return False
                        return True

                    if _m == "ttest_ind" and ok("dv", "group"):
                        return lambda: run_ttest_ind(data, spec["dv"], spec["group"])
                    if _m == "ttest_rel" and ok("var1", "var2"):
                        return lambda: run_ttest_rel(data, spec["var1"], spec["var2"])
                    if _m == "anova" and ok("dv", "group"):
                        return lambda: run_anova(data, spec["dv"], spec["group"])
                    if _m == "correlation" and ok(list_keys=("cols",)):
                        return lambda: run_correlation(data, spec["cols"],
                                                       spec.get("corr_method", "pearson"))
                    if _m == "chisquare" and ok("var1", "var2"):
                        return lambda: run_chisquare(data, spec["var1"], spec["var2"])
                    if _m == "cronbach" and ok(list_keys=("cols",)):
                        return lambda: run_cronbach(data, spec["cols"])
                    if _m == "regression" and ok("dv", list_keys=("ivs",)):
                        return lambda: run_regression(data, spec["dv"], spec["ivs"])
                    if _m == "hlm" and ok("dv", "group", list_keys=("ivs",)):
                        return lambda: run_hlm(data, spec["dv"], spec["ivs"], spec["group"])
                    if _m == "lcsm" and ok(list_keys=("waves",)):
                        if spec.get("group") and spec["group"] in _cols:
                            return lambda: run_lcsm_multigroup(data, spec["waves"], spec["group"])
                        return lambda: run_lcsm(data, spec["waves"])
                    if _m == "lca" and ok(list_keys=("cols",)):
                        return lambda: run_lca(data, spec["cols"],
                                               n_classes=int(spec.get("n_classes") or 0))
                    return None

                _specs = st.session_state.get("design_specs") or []
                if _specs:
                    st.markdown("#### ⚡ 연구문제별 분석 바로 실행")
                    st.caption("연구문제마다 제안된 분석 방법을 클릭 한 번으로 같은 데이터에 바로 실행해요. 결과는 아래와 '저장된 분석 결과'에 나타납니다.")
                    _last_rq = None
                    for _pi, _sp in enumerate(_specs[:6]):
                        if not isinstance(_sp, dict):
                            continue
                        _rq = str(_sp.get("연구문제") or "").strip()
                        if _rq and _rq != _last_rq:
                            st.markdown(f"**❓ {_rq}**")
                            _last_rq = _rq
                        _plabel = str(_sp.get("설명") or _sp.get("method", "분석"))
                        _pfn = _proposal_fn(_sp)
                        if _pfn is None:
                            st.caption(f"▫️ {_plabel} — 변수명 불일치로 실행 불가 (아래에서 직접 변수를 선택해 실행하세요)")
                            continue
                        if st.button(f"▶️ {_plabel}", key=f"prop_run_{_pi}", use_container_width=True):
                            _pres = None
                            try:
                                with st.spinner("통계 계산 중..."):
                                    _pres = _pfn()
                            except ValueError as _ve:
                                st.error(f"⚠️ {_ve}")
                            except Exception as _ex:
                                st.error(f"❌ 분석 실패: {_ex}")
                            if _pres:
                                _pint = _interp_stats(_pres["summary"])
                                _psave = f"[{_rq}] {_plabel}" if _rq else _plabel
                                st.session_state["stats_run"] = {
                                    "analysis": _psave, "result": _pres, "interp": _pint,
                                }
                                try:
                                    save_analysis(PROJ_DIR, _psave, _pres, _pint,
                                                  note=uploaded_data.name)
                                except Exception:
                                    pass
                    st.divider()

                analysis = st.selectbox("분석 방법", [
                    "독립표본 t검정 (두 집단 평균 비교)",
                    "대응표본 t검정 (사전·사후 등 짝지은 비교)",
                    "일원분산분석 ANOVA (3개 이상 집단)",
                    "상관분석 (Pearson/Spearman)",
                    "카이제곱 검정 (범주형 × 범주형)",
                    "신뢰도 분석 (Cronbach's α)",
                    "회귀분석 (중다회귀)",
                    "다층모형 HLM (임의절편)",
                    "잠재변화점수 LCSM (사전-사후 변화)",
                    "잠재계층분석 LCA",
                    "구조방정식 SEM",
                ])

                run_fn = None
                if not num_cols and not analysis.startswith("카이제곱"):
                    st.warning("수치형 변수가 없어 이 분석을 실행할 수 없어요.")
                elif analysis.startswith("독립표본"):
                    dv = st.selectbox("종속변수 (수치형)", num_cols)
                    grp = st.selectbox("집단변수 (정확히 2개 집단)", all_cols)
                    run_fn = lambda: run_ttest_ind(data, dv, grp)
                elif analysis.startswith("대응표본"):
                    v1 = st.selectbox("변수 1 (예: 사전점수)", num_cols)
                    v2 = st.selectbox("변수 2 (예: 사후점수)", num_cols,
                                      index=min(1, len(num_cols) - 1))
                    run_fn = lambda: run_ttest_rel(data, v1, v2)
                elif analysis.startswith("일원분산분석"):
                    dv = st.selectbox("종속변수 (수치형)", num_cols)
                    grp = st.selectbox("집단변수 (3개 이상 집단)", all_cols)
                    run_fn = lambda: run_anova(data, dv, grp)
                elif analysis.startswith("상관분석"):
                    cols = st.multiselect("분석할 변수 (2개 이상)", num_cols,
                                          default=num_cols[:min(3, len(num_cols))])
                    method = st.radio("상관계수", ["Pearson", "Spearman"], horizontal=True)
                    run_fn = lambda: run_correlation(data, cols, method.lower())
                elif analysis.startswith("카이제곱"):
                    v1 = st.selectbox("변수 1 (범주형)", all_cols)
                    v2 = st.selectbox("변수 2 (범주형)", all_cols,
                                      index=min(1, len(all_cols) - 1))
                    run_fn = lambda: run_chisquare(data, v1, v2)
                elif analysis.startswith("신뢰도"):
                    cols = st.multiselect("같은 척도의 문항들 (2개 이상)", num_cols)
                    run_fn = lambda: run_cronbach(data, cols)
                elif analysis.startswith("회귀분석"):
                    dv = st.selectbox("종속변수", num_cols)
                    ivs = st.multiselect("독립변수 (1개 이상)",
                                         [c for c in num_cols if c != dv])
                    run_fn = lambda: run_regression(data, dv, ivs)
                elif analysis.startswith("다층모형"):
                    dv = st.selectbox("종속변수 (1수준)", num_cols)
                    ivs = st.multiselect("독립변수 (1개 이상)",
                                         [c for c in num_cols if c != dv])
                    grp = st.selectbox("상위수준(2수준) 집단변수 — 예: 학교ID, 학급ID", all_cols)
                    run_fn = lambda: run_hlm(data, dv, ivs, grp)
                elif analysis.startswith("잠재변화점수"):
                    waves = st.multiselect(
                        "시점 변수 — 시간 순서대로 선택 (예: 사전점수 → 사후점수 → 추후점수)",
                        num_cols,
                        help="선택한 순서가 시간 순서로 사용돼요. 2개(사전-사후)부터 가능합니다.",
                    )
                    lcsm_mg = st.selectbox("다집단 비교 (선택)", ["사용 안 함"] + all_cols,
                                           key="lcsm_mg",
                                           help="집단변수를 선택하면 집단별 변화량·비례변화를 비교해요.")
                    if lcsm_mg == "사용 안 함":
                        run_fn = lambda: run_lcsm(data, waves)
                    else:
                        run_fn = lambda: run_lcsm_multigroup(data, waves, lcsm_mg)
                elif analysis.startswith("잠재계층"):
                    cols = st.multiselect("지표 변수 (2개 이상)", num_cols)
                    meas_label = st.radio("지표 유형",
                                          ["연속형 (리커트 평균, 점수 등)", "범주형 (예/아니오, 선택지 등)"],
                                          horizontal=True)
                    meas = "continuous" if meas_label.startswith("연속형") else "categorical"
                    k_label = st.selectbox("계층 수",
                                           ["자동 (BIC 최적 모형 선택)", "2", "3", "4", "5", "6"])
                    k_sel = 0 if k_label.startswith("자동") else int(k_label)
                    max_k = st.slider("탐색할 최대 계층 수", 3, 6, 5,
                                      help="1부터 이 수까지 모형을 적합해 AIC/BIC로 비교해요.")
                    run_fn = lambda: run_lca(data, cols, n_classes=k_sel,
                                             max_classes=max_k, measurement=meas)
                else:  # SEM
                    st.caption("사용 가능한 변수: " + ", ".join(num_cols[:30])
                               + ("..." if len(num_cols) > 30 else ""))
                    model_spec = st.text_area(
                        "SEM 모델식 (lavaan 스타일)",
                        placeholder=SEM_EXAMPLE, height=170,
                        help="=~ : 잠재변수 정의(측정모형) / ~ : 회귀 경로(구조모형) / ~~ : 공분산. 변수명은 데이터 열 이름과 일치해야 해요.",
                    )
                    mg_col = st.selectbox(
                        "다집단 비교 (선택)", ["사용 안 함"] + all_cols,
                        help="집단변수를 선택하면 집단별로 모형을 적합하고, 구조 경로가 집단 간에 다른지 z검정으로 비교해요. (예: 성별, 학교급)",
                    )
                    if mg_col == "사용 안 함":
                        run_fn = lambda: run_sem(data, model_spec)
                    else:
                        run_fn = lambda: run_sem_multigroup(data, model_spec, mg_col)

                interpret = st.checkbox("🤖 결과를 논문용 문장으로 해석", value=True,
                                        help="계산된 결과를 APA 표기를 포함한 '연구 결과' 절 문장으로 작성해드려요.")

                if run_fn and st.button("▶️ 분석 실행", use_container_width=True, type="primary"):
                    res = None
                    try:
                        with st.spinner("통계 계산 중..."):
                            res = run_fn()
                    except ValueError as ve:
                        st.error(f"⚠️ {ve}")
                    except Exception as ex:
                        st.error(f"❌ 분석 실패: {ex}")
                    if res:
                        interp = _interp_stats(res["summary"]) if interpret else None
                        st.session_state["stats_run"] = {
                            "analysis": analysis, "result": res, "interp": interp,
                        }
                        # 프로젝트별 영구 저장 (화면 이동·재접속해도 유지)
                        try:
                            save_analysis(PROJ_DIR, analysis, res, interp,
                                          note=uploaded_data.name)
                        except Exception:
                            st.warning("결과 저장에 실패했어요. (분석 결과는 아래에 표시됩니다)")

                saved = st.session_state.get("stats_run")
                if saved:
                    st.markdown(f"#### 결과 — {saved['analysis']}")
                    for tname, tdf in saved["result"]["tables"].items():
                        st.markdown(f"**{tname}**")
                        st.dataframe(tdf, use_container_width=True)
                    with st.expander("결과 요약 (텍스트)"):
                        st.text(saved["result"]["summary"])
                    if saved["interp"]:
                        st.markdown("#### 📝 논문용 결과 해석")
                        st.markdown(saved["interp"])
                    elif st.button("🤖 논문용 해석 생성 (Word 저장에 함께 담겨요)",
                                   key="stats_gen_interp"):
                        saved["interp"] = _interp_stats(saved["result"]["summary"])
                        st.session_state["stats_run"] = saved
                        try:
                            _recs = load_analyses(PROJ_DIR)
                            if _recs and _recs[0].get("summary") == saved["result"]["summary"]:
                                update_analysis_interp(PROJ_DIR, 0, saved["interp"])
                        except Exception:
                            pass
                        st.rerun()
                    _sd1, _sd2 = st.columns(2)
                    _safe_name = re.sub(r'[\\/:*?"<>|]', "_", saved["analysis"])[:30]
                    try:
                        _sd1.download_button(
                            "📄 Word로 저장 (.docx, 한글에서 열림)",
                            data=to_stats_docx(saved["analysis"], saved["result"]["tables"],
                                               saved["result"]["summary"], saved["interp"] or "",
                                               note=uploaded_data.name if uploaded_data is not None else ""),
                            file_name=f"분석결과_{_safe_name}.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            key="stats_docx_dl",
                        )
                    except Exception:
                        _sd1.caption("(.docx 생성 실패 — txt 저장을 이용해주세요)")
                    if saved["interp"]:
                        _sd2.download_button(
                            "📋 결과 해석만 (.txt)", saved["interp"],
                            file_name="통계결과해석.txt", mime="text/plain",
                            key="stats_interp_dl",
                        )

        except Exception as e:
            st.error(f"❌ 파일 로드 오류: {e}")

    # ── 저장된 분석 결과 (프로젝트별, 영구 보관) ──────────────
    st.divider()
    saved_records = load_analyses(PROJ_DIR)
    st.subheader(f"🗂️ 저장된 분석 결과 — {len(saved_records)}건")
    st.caption("분석을 실행하면 자동 저장돼요. 화면을 옮기거나 새로 접속해도 프로젝트별로 유지됩니다. (최근 30건)")
    if not saved_records:
        st.info("아직 저장된 분석이 없어요. 위에서 데이터를 업로드하고 분석을 실행해보세요.")
    for ridx, rec in enumerate(saved_records):
        note = f" · {rec['note']}" if rec.get("note") else ""
        with st.expander(f"📌 {rec['time']} · {rec['analysis']}{note}"):
            try:
                for tname, tdf in tables_from_record(rec).items():
                    st.markdown(f"**{tname}**")
                    st.dataframe(tdf, use_container_width=True)
            except Exception:
                st.text(rec.get("summary", "(표 복원 실패)"))
            if rec.get("interp"):
                st.markdown("**📝 논문용 결과 해석**")
                st.markdown(rec["interp"])
            elif rec.get("summary") and st.button(
                    "🤖 논문용 해석 생성 (Word 저장에 함께 담겨요)", key=f"rec_interp_{ridx}"):
                update_analysis_interp(PROJ_DIR, ridx, _interp_stats(rec["summary"]))
                st.rerun()
            dcol1, dcol2, dcol3 = st.columns([1, 1, 1])
            export_text = (
                f"[{rec['time']}] {rec['analysis']}{note}\n\n"
                f"== 결과 요약 ==\n{rec.get('summary', '')}\n\n"
                + (f"== 논문용 해석 ==\n{rec['interp']}" if rec.get("interp") else "")
            )
            _rec_fname = f"분석결과_{rec['time'].replace(':', '').replace(' ', '_')}"
            dcol1.download_button(
                "📋 저장 (.txt)", export_text,
                file_name=f"{_rec_fname}.txt",
                mime="text/plain", key=f"rec_dl_{ridx}",
            )
            try:
                dcol2.download_button(
                    "📄 Word (.docx, 한글 호환)",
                    data=to_stats_docx(rec["analysis"], tables_from_record(rec),
                                       rec.get("summary", ""), rec.get("interp") or "",
                                       note=f"{rec['time']}{note}"),
                    file_name=f"{_rec_fname}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"rec_docx_{ridx}",
                )
            except Exception:
                dcol2.caption("(.docx 생성 실패)")
            if dcol3.button("🗑️ 삭제", key=f"rec_del_{ridx}"):
                delete_analysis(PROJ_DIR, ridx)
                st.rerun()

    # ── 연구방법·통계 결과 절 작성 ────────────────────────────
    if saved_records:
        st.divider()
        st.subheader("✍️ 연구방법·통계 결과 작성")
        st.caption("저장된 통계 분석 결과를 바탕으로 논문의 '연구방법(자료 분석)' 절과 "
                   "'연구 결과' 절 초안을 실제 수치 그대로 작성해드려요.")

        MR_DRAFT_FILE = PROJ_DIR / "method_result_draft.md"

        _rec_labels = [f"{i + 1}. [{r['time']}] {r['analysis']}" for i, r in enumerate(saved_records)]
        _mr_sel = st.multiselect(
            "포함할 분석 결과", _rec_labels, default=_rec_labels,
            help="논문에 담을 분석만 남기세요. 같은 분석을 여러 번 실행했다면 최신 것 하나만 남기는 게 좋아요.",
        )
        _mr_profile = load_style_profile(str(STYLE_PROFILE))
        _mr_style = st.checkbox(
            "🖊️ 내 문체 반영", value=bool(_mr_profile), disabled=not _mr_profile, key="mr_style",
            help="사이드바에서 내 논문 스타일을 분석한 뒤 사용 가능해요." if not _mr_profile
            else "내 문체·어휘로 작성합니다.",
        )

        if st.button("✍️ 연구방법·결과 작성", use_container_width=True, disabled=not _mr_sel):
            _blocks = []
            for _i in sorted(_rec_labels.index(_s) for _s in _mr_sel):
                _r = saved_records[_i]
                try:
                    _tbl = "\n\n".join(f"[표] {_k}\n{_v.to_string()}"
                                       for _k, _v in tables_from_record(_r).items())
                except Exception:
                    _tbl = ""
                _b = f"### 분석: {_r['analysis']} ({_r['time']})\n결과 요약:\n{_r.get('summary', '')}"
                if _tbl:
                    _b += f"\n\n{_tbl[:3500]}"
                if _r.get("interp"):
                    _b += f"\n\n(기존 해석 참고)\n{_r['interp'][:1500]}"
                _blocks.append(_b)

            _ctx = f"\n연구 맥락: {research_context}" if research_context else ""
            _rq = ""
            _dsn = load_design(PROJ_DIR)
            if _dsn:
                _rq = f"\n\n## 연구문제·분석 설계 (절 구성의 기준으로 삼을 것)\n{_dsn['text'][:3000]}"
            _cb = (f"\n\n## 코딩북 (변수의 실제 의미 — 반드시 반영)\n{codebook_text[:3000]}"
                   if codebook_text else "")
            _style = build_style_instruction(_mr_profile) if (_mr_style and _mr_profile) else ""

            _mr_prompt = f"""아래는 실제 데이터로 실행한 통계 분석 결과입니다. 이를 바탕으로 논문 원고에 바로 쓸 수 있는 두 개의 절을 작성해주세요.{_ctx}{_rq}{_cb}

## 실행된 분석 결과
{chr(10).join(_blocks)[:30000]}

작성 형식 (마크다운, ## 절 제목 / ### 하위절 제목):

## 연구방법 — 자료 분석
- 각 연구문제(또는 분석 목적)에 어떤 통계 분석을 왜 사용했는지 서술하세요.
- 분석 절차, 유의수준(p < .05), 사용한 효과크기 지표를 언급하세요.
- 분석 도구는 Python 기반 통계 패키지(SciPy, statsmodels 등)로 사실대로 표기하세요 (SPSS 등으로 바꿔 쓰지 말 것).

## 연구 결과
- 연구문제 순서에 맞게 하위절(###)로 구성하세요. 연구문제가 명시돼 있으면 그 번호·문장을 그대로 사용하세요.
- APA 스타일 통계치 표기(M, SD, t, F, χ², r, β, p, 효과크기)를 포함한 학술적 한국어 문장으로 서술하세요.
- 표를 인용할 때는 서술 순서대로 <표 1>, <표 2> 번호를 붙이고, 어느 분석의 표인지 알 수 있게 표 제목을 함께 적으세요.
- 기술통계(평균·표준편차)가 표에 있으면 결과 서술에 함께 제시하세요.
- 유의하지 않은 결과도 있는 그대로 서술하고, 위 분석 결과에 없는 수치·통계량은 절대 만들어내지 마세요.
{_style}"""

            with st.spinner("Claude가 연구방법·결과 절을 작성 중..."):
                _mr_out, _mr_trunc = chat_with_claude(
                    [{"role": "user", "content": _mr_prompt}], return_truncated=True)
            if _mr_trunc:
                st.warning("⚠️ 출력이 길이 한도에 걸려 끝이 잘렸을 수 있어요. 포함할 분석 수를 줄여 다시 실행해보세요.")
            try:
                MR_DRAFT_FILE.write_text(_mr_out, encoding="utf-8")
            except Exception:
                pass
            st.session_state["mr_draft"] = _mr_out

        _mr_draft = st.session_state.get("mr_draft")
        if not _mr_draft and MR_DRAFT_FILE.exists():
            try:
                _mr_draft = MR_DRAFT_FILE.read_text(encoding="utf-8")
            except Exception:
                _mr_draft = None
        if _mr_draft:
            st.markdown("### 📄 작성된 초안")
            st.markdown(_mr_draft)
            _mc1, _mc2, _mc3 = st.columns([1, 1, 1])
            _mc1.download_button(
                "📋 저장 (.txt)", _mr_draft,
                file_name="연구방법_결과_초안.txt", mime="text/plain", key="mr_txt",
            )
            try:
                _mc2.download_button(
                    "📄 Word (.docx, 한글 호환)",
                    data=jf.build_docx_from_markdown(_mr_draft, title="연구방법 및 연구 결과 (초안)"),
                    file_name="연구방법_결과_초안.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key="mr_docx",
                )
            except Exception:
                _mc2.caption("(.docx 생성 실패)")
            if _mc3.button("🗑️ 초안 지우기", key="mr_del"):
                st.session_state.pop("mr_draft", None)
                try:
                    MR_DRAFT_FILE.unlink(missing_ok=True)
                except Exception:
                    pass
                st.rerun()

# ── 논문 구조 설계 ────────────────────────────────────────────
elif mode == "🏗️ 논문 구조 설계":
    st.subheader("논문 구조 설계")
    topic = st.text_input("연구 주제를 입력하세요",
                          placeholder="예: AI 튜터링 시스템이 학습 동기에 미치는 영향")
    research_type = st.selectbox("연구 유형",
                                 ["양적 연구", "질적 연구", "혼합 연구", "문헌 연구", "개발 연구"])

    # 데이터 분석 설계에서 저장한 연구문제·분석 방법 반영 (프로젝트별)
    _design = load_design(PROJ_DIR)
    use_design = False
    if _design:
        _dnote = f" · {_design['note']}" if _design.get("note") else ""
        use_design = st.checkbox(
            f"📊 데이터 분석 설계의 연구문제 반영 ({_design.get('time', '')}{_dnote})",
            value=True,
            help="데이터 분석 설계에서 제안받은 연구문제·분석 방법에 맞춰 논문 구조를 설계해요. "
                 "연구문제는 그대로 사용되고, 연구방법·결과 섹션이 분석 방법과 대응되게 구성됩니다.",
        )
        with st.expander("반영될 분석 설계 보기"):
            st.markdown(_design["text"])
    else:
        st.caption("💡 '📊 데이터 분석 설계'에서 분석 설계를 먼저 받으면, 그 연구문제에 맞춘 구조를 설계할 수 있어요.")

    if st.button("구조 설계 시작") and (topic or (use_design and _design)):
        topic_line = topic if topic else "(아래 분석 설계의 연구문제 참조)"
        prompt = f"다음 연구 주제로 {research_type} 논문 구조를 설계해주세요.\n\n주제: {topic_line}\n\n"
        if use_design and _design:
            prompt += (
                "아래는 이 연구의 데이터로 수립한 분석 설계입니다. 논문 구조는 반드시 "
                "여기 제시된 연구문제를 그대로 사용하고(임의로 바꾸거나 새로 만들지 말 것), "
                "서론에는 연구문제 제시를, 연구방법·결과 섹션은 각 연구문제의 분석 방법과 "
                "1:1로 대응되게 설계하세요.\n\n"
                f"## 분석 설계 (연구문제·분석 방법)\n{_design['text'][:6000]}\n\n"
            )
        prompt += "각 섹션별 핵심 내용과 작성 전략을 포함해주세요."
        st.session_state.messages.append({"role": "user", "content": prompt})

# ── 글쓰기 교정 ───────────────────────────────────────────────
elif mode == "✍️ 글쓰기 교정":
    st.subheader("글쓰기 교정")

    corr_file = st.file_uploader(
        "Word(.docx), 한글(.hwp/.hwpx), 텍스트(.txt) 파일 업로드 (선택)",
        type=["docx", "hwp", "hwpx", "txt"],
        help="파일을 올리면 내용을 추출해 교정해요. 아래에 직접 입력해도 됩니다.",
    )
    corr_source = None
    if corr_file:
        try:
            _cname = corr_file.name.lower()
            if _cname.endswith(".docx"):
                from docx import Document
                _doc = Document(corr_file)
                corr_source = "\n".join(p.text for p in _doc.paragraphs if p.text.strip())
            elif _cname.endswith(".hwpx"):
                from data_analyzer import extract_hwpx_text
                corr_source = extract_hwpx_text(corr_file)
            elif _cname.endswith(".hwp"):
                from data_analyzer import extract_hwp_text
                corr_source = extract_hwp_text(corr_file)
            else:
                corr_source = corr_file.read().decode("utf-8", errors="ignore")
        except Exception as e:
            st.error(f"❌ 파일을 읽지 못했어요: {e}")
        if corr_source is not None and not corr_source.strip():
            st.warning("파일에서 텍스트를 찾지 못했어요. (스캔 이미지 문서는 지원되지 않아요)")
            corr_source = None

    corr_inplace_mode = False
    if corr_source and corr_file.name.lower().endswith((".docx", ".hwpx")):
        corr_method = st.radio(
            "교정 방식",
            ["🧩 원본 서식 유지 — 표·제목·레이아웃 보존 (권장)",
             "📝 텍스트만 — 범위 선택 가능"],
            horizontal=True,
            help="원본 서식 유지: 문서 구조는 그대로 두고 문단 텍스트만 교정해요. 표는 표대로 유지되고 수정된 단어만 빨간색이 됩니다.",
        )
        corr_inplace_mode = corr_method.startswith("🧩")

    if corr_source:
        paras = [p.strip() for p in corr_source.splitlines() if p.strip()]
        st.success(f"✅ '{corr_file.name}' 불러옴 — 문단 {len(paras)}개, 총 {len(corr_source):,}자")
        if corr_inplace_mode:
            text_input = corr_source  # 버튼 활성화용 (실제 교정은 원본 구조 기준)
        elif len(corr_source) > 6000:
            corr_scope = st.radio(
                "교정 범위", ["📄 전체 문서 (자동 분할 교정)", "✂️ 문단 범위 선택"],
                horizontal=True,
                help="전체 문서: 긴 글을 여러 구간으로 자동 분할해 차례로 교정한 뒤 이어붙여요.",
            )
            if corr_scope.startswith("✂️"):
                _acc, _end_default = 0, 1
                for _i, _p in enumerate(paras):
                    _acc += len(_p)
                    if _acc > 6000:
                        break
                    _end_default = _i + 1
                _rng = st.slider("교정할 문단 범위", 1, len(paras), (1, _end_default))
                text_input = "\n\n".join(paras[_rng[0] - 1:_rng[1]])
                st.caption(f"선택된 분량: 문단 {_rng[1] - _rng[0] + 1}개, {len(text_input):,}자")
            else:
                text_input = "\n\n".join(paras)
                _n_chunks = len(_split_for_correction(text_input))
                st.info(f"전체 {len(text_input):,}자를 {_n_chunks}개 구간으로 나눠 차례로 교정해요. "
                        f"(구간당 30초~1분, 예상 {_n_chunks}~{_n_chunks*2}분)")
        else:
            text_input = "\n\n".join(paras)
        with st.expander("불러온 내용 미리보기"):
            st.text(text_input[:2000] + ("..." if len(text_input) > 2000 else ""))
    else:
        text_input = st.text_area("교정할 문장/문단을 입력하세요", height=200)
    correction_type = st.selectbox("교정 유형",
        ["학술체로 변환", "문장 명확성 개선", "논리 흐름 개선", "전체 교정"])
    corr_logic = lr.uses_logic(correction_type)
    corr_strength = lr.STRENGTH_STRONG
    if corr_logic:
        corr_strength = st.radio(
            "논리 수정 강도", lr.STRENGTHS, horizontal=True,
            help="강하게: 논리가 서지 않는 문장을 다시 쓰고, 빠진 연결 문장을 보태고, "
                 "근거보다 센 주장은 수위를 낮춰요. 보통: 원문 문장을 살리고 접속어·연결만 손봐요.",
        )
        st.caption("🧠 교정 전에 글 전체를 한 번 읽고 논리 진단(주장–근거, 비약, 과잉 일반화, 모순, "
                   "문단 연결 등)을 한 뒤, 그 진단을 반영해 교정해요. 글에 없는 근거·인용은 지어내지 않고 "
                   "'저자 확인 필요'로 남깁니다.")

    corr_style_profile = load_style_profile(str(STYLE_PROFILE))
    use_my_style_corr = st.checkbox(
        "🖊️ 내 문체 반영",
        value=bool(corr_style_profile),
        disabled=not corr_style_profile,
        help="사이드바에서 내 논문 스타일을 분석한 뒤 사용 가능해요." if not corr_style_profile else "교정할 때 내 고유 문체·어휘를 유지합니다.",
    )

    # ── 인용 보강 제안: 글은 고치지 않고, 어디에 어떤 인용을 넣으면 좋을지 정리 ──
    _sug_ready = my_library.is_ready() or library.is_ready()
    with st.expander("📌 인용 보강 제안 — 내 논문에서 인용했던 문헌·라이브러리 문헌을 어디에 넣으면 좋을지 정리",
                     expanded=bool(st.session_state.get("corr_cite_suggest"))):
        st.caption(
            "교정과 별개로, 이 글에서 인용을 추가하면 좋을 곳을 찾아 정리해요. "
            "🥇 내 논문에서 내가 인용했던 문헌(원문이 라이브러리에 있으면 원문 대조) → 🥈 프로젝트 라이브러리 순으로 추천합니다. "
            f"· 내 논문 {my_library.count_papers() if my_library.is_ready() else 0}편"
            f" · 라이브러리 {library.count_papers() if library.is_ready() else 0}편")
        if not _sug_ready:
            st.info("학습된 내 논문이나 프로젝트 라이브러리가 있어야 쓸 수 있어요.")
        if st.button("📌 인용 보강 제안 받기", key="corr_cite_btn", disabled=not _sug_ready):
            _stext = (text_input or "").strip()
            if not _stext:
                st.warning("교정할 글을 먼저 입력하거나 파일을 올려 주세요.")
            else:
                _SUG_LIMIT = 15000
                _cut = len(_stext) > _SUG_LIMIT
                with st.spinner("내 논문과 라이브러리에서 인용 후보를 찾는 중..."):
                    _splan = cp.build_cite_plan(_stext[:_SUG_LIMIT], my_library, library, top_k=6)
                if cp.plan_is_empty(_splan):
                    st.session_state.pop("corr_cite_suggest", None)
                    st.error("이 글과 관련된 문헌을 내 논문·라이브러리에서 찾지 못했어요.")
                else:
                    with st.spinner("인용을 넣을 곳을 정리하는 중..."):
                        _stxt, _strunc = _run_cite_prompt(
                            cp.build_suggest_prompt(_stext[:_SUG_LIMIT], _splan))
                    st.session_state["corr_cite_suggest"] = {
                        "text": _stxt, "truncated": _strunc, "plan": _splan, "cut": _cut}
        _sg = st.session_state.get("corr_cite_suggest")
        if _sg:
            if _sg["cut"]:
                st.warning("글이 길어 앞 15,000자만 검토했어요. 나머지는 문단 범위를 나눠 다시 실행해 주세요.")
            if _sg["truncated"]:
                st.warning("⚠️ 출력이 길어 끝부분이 잘렸을 수 있어요.")
            render_cite_plan(_sg["plan"])
            st.markdown(_sg["text"])
            _sc1, _sc2 = st.columns(2)
            _sc1.download_button("📋 제안 저장 (.txt)", _sg["text"], file_name="인용보강제안.txt",
                                 mime="text/plain", key="corr_cite_dl")
            if _sc2.button("🗑️ 제안 지우기", key="corr_cite_clear"):
                st.session_state.pop("corr_cite_suggest", None)
                st.rerun()

    if corr_inplace_mode and st.button("교정 시작", key="corr_inplace_start") and text_input:
        style_section = build_style_instruction(corr_style_profile) if use_my_style_corr else ""
        _raw = corr_file.getvalue()
        _is_docx = corr_file.name.lower().endswith(".docx")
        try:
            if _is_docx:
                _doc, _pobjs, _texts = ir.collect_docx(io.BytesIO(_raw))
            else:
                _state, _texts = ir.collect_hwpx(_raw)
        except Exception as e:
            st.error(f"❌ 문서 구조를 읽지 못했어요: {e}")
            _texts = []
        if _texts:
            _chunks = ir.chunk_numbered(_texts)
            _cmap, _notes, _trunc_any = {}, [], False
            _diag, _diag_clipped = _run_logic_diagnosis(_texts) if corr_logic else ("", False)
            _guide = lr.build_type_guide(correction_type, corr_strength, inplace=True)
            _prog = st.progress(0, text=f"교정 중... (0/{len(_chunks)})") if len(_chunks) > 1 else None
            for _ci, (_start, _block) in enumerate(_chunks):
                _last = _chunks[_ci + 1][0] if _ci + 1 < len(_chunks) else len(_texts)
                _prompt = f"""다음은 문서에서 추출한 문단들입니다 (⟦번호⟧ 문단). 각 문단을 '{correction_type}' 관점에서 교정해주세요.
{style_section}
{_guide}
{lr.build_diagnosis_block(_diag, _start + 1, _last)}
[문단들]
{_block}

규칙 (반드시 지킬 것):
1. 출력도 같은 형식으로: ⟦번호⟧ 교정된 문단. 입력의 모든 번호를 빠짐없이 같은 번호로 출력.
2. 문단을 합치거나 나누지 말고, 새 문단을 추가하지 마세요.
3. 제목, 표 셀의 숫자·변수명·짧은 항목명은 교정하지 말고 그대로 출력하세요.
4. 수정할 필요 없는 문단도 번호와 함께 원문 그대로 출력하세요.
5. 기호·표기는 원문 그대로 유지하세요: 부등호(p<.05, t<2.0 등)를 등호로 바꾸거나
   지우지 말고, 꺾쇠괄호 표기(<표 1>, <그림 2>, <Figure 1> 등)도 제거·변경하지 마세요.
   통계 수치·기호는 문장만 다듬고 값과 기호 자체는 절대 바꾸지 마세요.

마지막에:
[수정 설명]
{lr.explanation_format(corr_logic, bool(_diag))}"""
                with st.spinner(f"교정 중... ({_ci + 1}/{len(_chunks)} 구간)"):
                    _resp, _tr = chat_with_claude(
                        [{"role": "user", "content": _prompt}], return_truncated=True)
                _trunc_any = _trunc_any or _tr
                _m, _expl = ir.parse_numbered(_resp, _texts)
                _cmap.update(_m)
                if _expl:
                    _notes.append(f"[구간 {_ci + 1}]\n{_expl}" if len(_chunks) > 1 else _expl)
                if _prog:
                    _prog.progress((_ci + 1) / len(_chunks),
                                   text=f"교정 중... ({_ci + 1}/{len(_chunks)})")
            if _prog:
                _prog.empty()
            if _trunc_any:
                st.warning("⚠️ 일부 구간 출력이 잘렸을 수 있어요. 결과를 확인해주세요.")
            _corrected = [_cmap.get(_i, _t) for _i, _t in enumerate(_texts)]
            try:
                if _is_docx:
                    _out, _n = ir.apply_docx(_doc, _pobjs, _corrected)
                    _fname, _mime = "교정_서식유지.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                else:
                    _out, _n = ir.apply_hwpx(_state, _corrected)
                    _fname, _mime = "교정_서식유지.hwpx", "application/octet-stream"
                st.session_state["corr_inplace"] = {
                    "bytes": _out, "fname": _fname, "mime": _mime, "n": _n,
                    "texts": _texts, "corrected": _corrected,
                    "explanation": "\n\n".join(_notes),
                    "diagnosis": _diag, "diag_clipped": _diag_clipped,
                }
                st.session_state.pop("corr_result", None)
            except Exception as e:
                st.error(f"❌ 교정 결과를 문서에 반영하지 못했어요: {e}")

    if st.session_state.get("corr_inplace"):
        _ci_res = st.session_state["corr_inplace"]
        st.markdown(f"#### 교정 결과 (원본 서식 유지) — 문단 {_ci_res['n']}개 수정, "
                    f"<span style='color:#d32f2f'>빨간색</span> = 수정 부분",
                    unsafe_allow_html=True)
        _render_logic_diagnosis(_ci_res, "corr_inplace_diag_dl")
        _drift_msgs = []
        for _i, (_o, _c) in enumerate(zip(_ci_res["texts"], _ci_res["corrected"])):
            _miss, _add = _notation_drift(_o, _c or _o)
            if _miss or _add:
                _bits = []
                if _miss:
                    _bits.append("사라짐 " + ", ".join(f"`{x}`" for x in _miss[:5]))
                if _add:
                    _bits.append("생김 " + ", ".join(f"`{x}`" for x in _add[:5]))
                _drift_msgs.append(f"문단 {_i + 1} — " + " · ".join(_bits))
        if _drift_msgs:
            st.warning("⚠️ 교정 전후에 숫자·기호 표기가 달라진 문단이 있어요 — 원문과 대조해 확인해주세요.\n\n"
                       + "\n".join(f"- {m}" for m in _drift_msgs[:10])
                       + (f"\n- ...외 {len(_drift_msgs) - 10}개 문단" if len(_drift_msgs) > 10 else ""))
        _changed_pairs = [(i, o, c) for i, (o, c) in
                          enumerate(zip(_ci_res["texts"], _ci_res["corrected"]))
                          if o.strip() != (c or "").strip()]
        with st.expander(f"수정된 문단 미리보기 ({len(_changed_pairs)}개)", expanded=True):
            for _i, _o, _c in _changed_pairs[:50]:
                _ps = []
                for _seg, _chg in diff_segments(_o, _c):
                    _e = _html.escape(_seg)
                    _ps.append(f"<span style='color:#d32f2f;font-weight:600'>{_e}</span>" if _chg else _e)
                st.markdown(f"<div style='margin-bottom:10px'><b>문단 {_i + 1}</b><br>"
                            + "".join(_ps) + "</div>", unsafe_allow_html=True)
            if len(_changed_pairs) > 50:
                st.caption(f"...외 {len(_changed_pairs) - 50}개 (다운로드 파일에는 전부 반영)")
        if _ci_res["explanation"]:
            with st.expander("수정 설명 보기"):
                st.markdown(_ci_res["explanation"])
        st.download_button(
            f"📄 원본 서식 그대로 저장 ({_ci_res['fname'].split('.')[-1]}, 빨간 표시)",
            data=_ci_res["bytes"], file_name=_ci_res["fname"], mime=_ci_res["mime"],
            key="corr_inplace_dl",
        )

    if not corr_inplace_mode and st.button("교정 시작", key="corr_text_start") and text_input:
        style_section = build_style_instruction(corr_style_profile) if use_my_style_corr else ""
        chunks = _split_for_correction(text_input)
        correcteds, notes, truncated_any = [], [], False
        _diag, _diag_clipped = (
            _run_logic_diagnosis([p for p in text_input.splitlines() if p.strip()])
            if corr_logic else ("", False))
        _guide = lr.build_type_guide(correction_type, corr_strength, inplace=False)
        _para_pos = 0
        prog = st.progress(0, text=f"교정 중... (0/{len(chunks)} 구간)") if len(chunks) > 1 else None
        for ci, chunk in enumerate(chunks):
            _n_para = max(1, len([p for p in chunk.splitlines() if p.strip()]))
            _first, _para_pos = _para_pos + 1, _para_pos + _n_para
            prompt = f"""다음 글을 '{correction_type}' 관점에서 교정해주세요.
{style_section}
{_guide}
{lr.build_diagnosis_block(_diag, _first, _para_pos)}
[원문]
{chunk}

규칙 (반드시 지킬 것):
- 기호·표기는 원문 그대로 유지하세요: 부등호(p<.05, t<2.0 등)를 등호로 바꾸거나
  지우지 말고, 꺾쇠괄호 표기(<표 1>, <그림 2>, <Figure 1> 등)도 제거·변경하지 마세요.
  통계 수치·기호는 문장만 다듬고 값과 기호 자체는 절대 바꾸지 마세요.

출력 형식 (반드시 지킬 것):
[교정문]
(교정된 전체 글만 출력. 머리말·설명·마크다운 서식 없이 순수한 글만. 원문의 모든 문단을 빠짐없이 다룰 것)
[교정 끝]
[수정 설명]
{lr.explanation_format(corr_logic, bool(_diag))}"""
            with st.spinner(f"교정 중... ({ci + 1}/{len(chunks)} 구간)"):
                corr_resp, _trunc = chat_with_claude(
                    [{"role": "user", "content": prompt}], return_truncated=True)
            truncated_any = truncated_any or _trunc
            _corr, _expl = _parse_correction(corr_resp)
            correcteds.append(_corr)
            if _expl:
                notes.append(f"[구간 {ci + 1}]\n{_expl}" if len(chunks) > 1 else _expl)
            if prog:
                prog.progress((ci + 1) / len(chunks),
                              text=f"교정 중... ({ci + 1}/{len(chunks)} 구간)")
        if prog:
            prog.empty()
        if truncated_any:
            st.warning("⚠️ 일부 구간의 출력이 잘렸을 수 있어요. 결과에서 빠진 부분이 보이면 해당 부분만 범위 선택으로 다시 교정해주세요.")
        st.session_state["corr_result"] = {
            "original": text_input,
            "corrected": "\n\n".join(correcteds),
            "explanation": "\n\n".join(notes),
            "diagnosis": _diag, "diag_clipped": _diag_clipped,
        }
        st.session_state.pop("corr_inplace", None)

    corr_res = st.session_state.get("corr_result")
    if corr_res:
        st.markdown("#### 교정 결과 — <span style='color:#d32f2f'>빨간색</span> = 수정된 부분",
                    unsafe_allow_html=True)
        _render_logic_diagnosis(corr_res, "corr_diag_dl")
        _warn_notation_drift(corr_res["original"], corr_res["corrected"])
        _parts = []
        for _seg, _chg in diff_segments(corr_res["original"], corr_res["corrected"]):
            _esc = _html.escape(_seg).replace("\n", "<br>")
            _parts.append(
                f"<span style='color:#d32f2f;font-weight:600'>{_esc}</span>" if _chg else _esc)
        st.markdown(
            "<div style='line-height:1.9;border:1px solid #ddd;border-radius:8px;"
            "padding:14px;background:#fafafa'>" + "".join(_parts) + "</div>",
            unsafe_allow_html=True)
        if corr_res["explanation"]:
            with st.expander("수정 설명 보기", expanded=True):
                st.markdown(corr_res["explanation"])
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "📄 Word (.docx, 빨간 표시)",
            data=to_word_redline(corr_res["original"], corr_res["corrected"],
                                 corr_res["explanation"]),
            file_name="교정결과_빨간표시.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key="corr_docx",
        )
        dl2.download_button(
            "📄 한글 (.hwpx, 빨간 표시)",
            data=to_hwpx_redline(corr_res["original"], corr_res["corrected"],
                                 corr_res["explanation"]),
            file_name="교정결과_빨간표시.hwpx",
            mime="application/octet-stream",
            key="corr_hwpx",
        )
        dl3.download_button(
            "📋 교정문만 (.txt)", corr_res["corrected"],
            file_name="교정결과.txt", mime="text/plain", key="corr_txt",
        )

# ── 학술지 형식 · 참고문헌 변환 (통합) ────────────────────────
elif mode == "🔖 학술지 형식 · 참고문헌 변환":
    st.subheader("🔖 학술지 형식 맞추기 · 참고문헌 변환")
    tab_journal, tab_ref = st.tabs(["📐 학술지 형식 맞추기", "🔖 참고문헌 변환"])

    # ── 탭 1: 학술지 형식 맞추기 ──────────────────────────────
    with tab_journal:
        JFMT_FILE = PROJ_DIR / "journal_format.json"
        st.markdown("##### 1) 학술지 형식 규정 등록")
        st.caption("학술지 투고규정 웹주소를 넣거나 규정·템플릿 파일을 올리면, 그 형식(인용·구조·레이아웃)을 학습해요. 프로젝트에 저장됩니다.")

        jf_url = st.text_input("투고규정 웹주소 (선택)",
                               placeholder="예: https://학술지사이트/author-guidelines")
        jf_file = st.file_uploader("또는 규정·템플릿 파일 업로드 (선택)",
                                   type=["pdf", "docx", "hwp", "hwpx", "txt", "xlsx", "csv"],
                                   key="jfmt_src")
        if st.button("📖 형식 규칙 분석", use_container_width=True,
                     disabled=not (jf_url.strip() or jf_file)):
            src_text = ""
            try:
                if jf_file:
                    with st.spinner("규정 파일 읽는 중..."):
                        src_text = load_codebook_text(jf_file)
                elif jf_url.strip():
                    with st.spinner("웹페이지에서 규정 가져오는 중..."):
                        src_text = jf.fetch_url_text(jf_url)
            except Exception as e:
                st.error(f"❌ 규정을 가져오지 못했어요: {e}")
            if src_text.strip():
                rule_prompt = f"""다음은 한 학술지의 투고 규정(author guidelines)입니다. 원고를 이 학술지 형식에 맞게 편집하기 위한 '형식 규칙 요약'을 작성하세요.

[투고 규정 원문]
{src_text[:12000]}

다음을 포함해 한국어로 정리하세요:
1. 인용·참고문헌 스타일 (본문 인용 방식 + 참고문헌 목록 형식, 가능하면 예시)
2. 원고 구조 (제목/초록 단어수/키워드 개수/섹션 순서/소제목 단계)
3. 표·그림 캡션 규칙
4. 기타 표기 규칙(숫자, 약어, 단위 등)
규정에 없는 항목은 "규정에 명시 없음"이라고 쓰세요. 지어내지 마세요.

마지막에 문서 레이아웃을 아래 형식의 JSON으로 출력하세요(규정에 없으면 일반 기본값 추정, 값은 숫자만):
[레이아웃]
```json
{{"font": "한글 글꼴명 또는 빈문자열", "size_pt": 10, "line_spacing": 1.6, "margin_cm": {{"top": 2.5, "bottom": 2.5, "left": 2.5, "right": 2.5}}}}
```"""
                with st.spinner("Claude가 형식 규칙 분석 중..."):
                    rule_resp = chat_with_claude([{"role": "user", "content": rule_prompt}])
                layout = dict(jf.DEFAULT_LAYOUT)
                _lm = re.search(r"\[레이아웃\].*?```json\s*(.*?)```", rule_resp, re.S)
                rulebook = rule_resp
                if _lm:
                    try:
                        layout = {**jf.DEFAULT_LAYOUT, **json.loads(_lm.group(1))}
                    except Exception:
                        pass
                    rulebook = rule_resp[:_lm.start()].strip()
                JFMT_FILE.write_text(json.dumps(
                    {"rulebook": rulebook, "layout": layout,
                     "source": (jf_file.name if jf_file else jf_url)},
                    ensure_ascii=False), encoding="utf-8")
                st.success("✅ 형식 규칙 저장 완료")
                st.rerun()

        saved_fmt = None
        if JFMT_FILE.exists():
            try:
                saved_fmt = json.loads(JFMT_FILE.read_text(encoding="utf-8"))
            except Exception:
                saved_fmt = None
        if saved_fmt:
            st.success(f"✅ 등록된 형식: {saved_fmt.get('source', '(파일)')}")
            with st.expander("형식 규칙 보기"):
                st.markdown(saved_fmt.get("rulebook", ""))
                st.caption(f"레이아웃: {saved_fmt.get('layout')}")
            if st.button("🗑️ 형식 삭제", key="jfmt_del"):
                JFMT_FILE.unlink()
                st.rerun()

            st.divider()
            st.markdown("##### 2) 원고를 이 형식으로 편집")
            ms_file = st.file_uploader("원고 업로드 (docx/hwpx/txt)",
                                       type=["docx", "hwp", "hwpx", "txt"], key="jfmt_ms")
            if st.button("✨ 형식 맞추기 실행", use_container_width=True, disabled=not ms_file):
                try:
                    with st.spinner("원고 읽는 중..."):
                        ms_text = load_codebook_text(ms_file)
                except Exception as e:
                    ms_text = ""
                    st.error(f"❌ 원고를 읽지 못했어요: {e}")
                if ms_text.strip():
                    chunks = _split_for_correction(ms_text, limit=4000)
                    if len(chunks) > 1:
                        st.info(f"원고가 길어 {len(chunks)}개 구간으로 나눠 편집해요.")
                    parts = []
                    prog = st.progress(0.0) if len(chunks) > 1 else None
                    for ci, chunk in enumerate(chunks):
                        fmt_prompt = f"""아래 [형식 규칙]에 맞게 [원고]를 재편집하세요.

[형식 규칙]
{saved_fmt['rulebook'][:6000]}

[원고]
{chunk}

지침:
1. 인용·참고문헌 표기를 규칙의 스타일로 바꾸세요. 학술지명에 따옴표 금지.
2. 섹션 구조와 소제목을 규칙에 맞게 정리하되, 제목은 마크다운으로 표시: 대제목 "# ", 중제목 "## ", 소제목 "### ". 본문은 그대로 문단.
3. 원고의 내용을 빠짐없이 포함하고, 없는 사실·인용을 지어내지 마세요.
4. 재편집된 원고만 출력하세요(설명 없이)."""
                        with st.spinner(f"형식 맞추는 중... ({ci + 1}/{len(chunks)})"):
                            parts.append(chat_with_claude([{"role": "user", "content": fmt_prompt}]))
                        if prog:
                            prog.progress((ci + 1) / len(chunks))
                    if prog:
                        prog.empty()
                    formatted_md = "\n\n".join(parts)
                    st.session_state["jfmt_result"] = {
                        "md": formatted_md, "layout": saved_fmt.get("layout"),
                        "name": ms_file.name.rsplit(".", 1)[0],
                    }

            jr = st.session_state.get("jfmt_result")
            if jr:
                st.divider()
                st.markdown("##### 편집 결과")
                st.markdown(jr["md"][:4000] + ("\n\n...(이하 생략, 파일에는 전체 포함)" if len(jr["md"]) > 4000 else ""))
                d1, d2, d3 = st.columns(3)
                d1.download_button(
                    "📄 Word (.docx, 형식 적용)",
                    data=jf.build_docx_from_markdown(jr["md"], jr["layout"]),
                    file_name=f"{jr['name']}_형식적용.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key="jfmt_docx")
                d2.download_button(
                    "📄 한글 (.hwpx)",
                    data=jf.build_hwpx_from_markdown(jr["md"]),
                    file_name=f"{jr['name']}_형식적용.hwpx",
                    mime="application/octet-stream", key="jfmt_hwpx")
                d3.download_button(
                    "📋 텍스트 (.txt)", jr["md"],
                    file_name=f"{jr['name']}_형식적용.txt",
                    mime="text/plain", key="jfmt_txt")
                st.caption("※ 레이아웃(여백·글꼴·줄간격)은 Word(.docx)에 정확히 적용돼요. hwpx는 내용 위주입니다.")
        else:
            st.info("먼저 위에서 학술지 형식 규정을 등록하세요.")

    # ── 탭 2: 참고문헌 변환 ───────────────────────────────────
    with tab_ref:
        ref_input = st.text_area("참고문헌 정보를 입력하세요", height=150,
                                 placeholder="예: 저자명, 출판연도, 제목, 학술지명, 권호, 페이지")
        ref_format = st.selectbox("변환할 형식",
                                  ["APA 7판", "MLA", "Chicago", "한국 학술지 형식",
                                   "등록한 학술지 형식"])
        if st.button("변환 시작", key="ref_convert") and ref_input:
            fmt_desc = ref_format
            if ref_format == "등록한 학술지 형식":
                _sf = None
                if (PROJ_DIR / "journal_format.json").exists():
                    try:
                        _sf = json.loads((PROJ_DIR / "journal_format.json").read_text(encoding="utf-8"))
                    except Exception:
                        _sf = None
                if _sf:
                    fmt_desc = f"아래 학술지 형식 규칙에 따른 참고문헌 형식:\n{_sf['rulebook'][:3000]}"
                else:
                    st.warning("등록된 학술지 형식이 없어요. '학술지 형식 맞추기' 탭에서 먼저 등록하세요.")
                    fmt_desc = "APA 7판"
            prompt = f"""다음 정보를 {fmt_desc} 으로 참고문헌을 변환해주세요:

{ref_input}

표기 규칙:
- 학술지 이름에 따옴표를 붙이지 마세요. 규정에 따라 학술지명과 권 번호는 이탤릭으로 표기하세요.
- 논문 제목에도 따옴표를 붙이지 마세요 (해당 형식이 요구하는 경우에만 예외)."""
            with st.spinner("변환 중..."):
                st.session_state["ref_result"] = chat_with_claude(
                    [{"role": "user", "content": prompt}])
        if st.session_state.get("ref_result"):
            st.markdown("#### 변환 결과")
            st.markdown(st.session_state["ref_result"])
            st.download_button("📋 저장 (.txt)", st.session_state["ref_result"],
                               file_name="참고문헌.txt", mime="text/plain", key="ref_dl")

# ── 대화 기록 표시 ────────────────────────────────────────────
if mode in ["💬 자유 질문", "🏗️ 논문 구조 설계"]:
    # 자유 질문: 내 논문 + 참고문헌 라이브러리를 검색해 근거로 넘긴다 (끄면 일반 대화)
    use_docs = False
    if mode == "💬 자유 질문":
        # (색인 갱신은 사이드바에서 백그라운드로 처리 — 여기서는 상태만 표시)
        if my_library.indexing:
            st.caption("🔎 내 논문 검색 색인을 만들고 있어요. 끝나면 새로고침 후 내 논문에 대해 질문할 수 있어요.")
        _n_my = my_library.count_papers() if my_library.is_ready() else 0
        _n_lib = library.count_papers() if library.is_ready() else 0
        _has_docs = (_n_my + _n_lib) > 0
        use_docs = st.checkbox(
            f"📎 내 자료 참고해 답하기 — 내 논문 {_n_my}편 · 참고문헌 라이브러리 {_n_lib}편",
            value=_has_docs, disabled=not _has_docs, key="chat_use_docs",
            help="질문마다 저장소의 내 논문(사이드바 업로드)과 현재 프로젝트의 참고문헌 라이브러리를 검색해 "
                 "관련 내용을 근거로 답해요." if _has_docs
            else "사이드바에 내 논문 PDF를 올리거나, 단락 작성 모드에서 참고문헌을 학습시키면 사용할 수 있어요.",
        )
    _chat_refs = st.session_state.setdefault("chat_refs", {})

    for _mi, msg in enumerate(st.session_state.messages):
        display_content = msg["content"]
        if len(display_content) > 500 and msg["role"] == "user":
            display_content = display_content[:300] + "\n\n...(내용 생략)..."
        with st.chat_message(msg["role"]):
            st.write(display_content)
            _refs = _chat_refs.get(str(_mi)) if msg["role"] == "assistant" else None
            if _refs:
                with st.expander(f"📎 참고한 자료 {len(_refs)}개"):
                    for r in _refs:
                        st.caption(f"[{r['kind']}] {r['source']} (관련도 {r['score']:.2f})")

    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        _q = st.session_state.messages[-1]["content"]
        _api_msgs = st.session_state.messages
        _refs = []
        if use_docs:
            with st.spinner("내 논문·라이브러리에서 관련 내용 찾는 중..."):
                _ctx, _refs = build_chat_context(_q, library, my_library)
            if _ctx:
                # 마지막 질문에만 근거를 붙여 전송 — 화면·기록에는 원래 질문만 남김
                _api_msgs = st.session_state.messages[:-1] + [
                    {"role": "user", "content": augment_question(_q, _ctx)}]
        with st.chat_message("assistant"):
            with st.spinner("답변 생성 중..."):
                response, truncated = chat_with_claude(_api_msgs, return_truncated=True)
                st.write(response)
                if truncated:
                    st.warning("⚠️ 답변이 길어 출력이 일부 잘렸어요. 항목 수를 나눠서 다시 시도하면 전부 표시됩니다.")
                if _refs:
                    with st.expander(f"📎 참고한 자료 {len(_refs)}개"):
                        for r in _refs:
                            st.caption(f"[{r['kind']}] {r['source']} (관련도 {r['score']:.2f})")
                elif use_docs:
                    st.caption("📎 저장소에서 이 질문과 관련된 내용을 찾지 못해 일반 지식으로 답했어요.")
        if _refs:
            _chat_refs[str(len(st.session_state.messages))] = _refs
        st.session_state.messages.append({"role": "assistant", "content": response})

    if mode == "💬 자유 질문":
        user_input = st.chat_input("논문 작성에 대해 무엇이든 물어보세요... (내 논문에 대해서도 질문 가능)")
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            st.rerun()
