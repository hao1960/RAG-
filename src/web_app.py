"""本地 Web 前端服务。

运行：
    python -m src.web_app

打开：
    http://127.0.0.1:8000

只使用 Python 标准库提供 HTTP 服务，避免引入额外 Web 框架依赖。
"""
from __future__ import annotations

import json
import hashlib
import mimetypes
import re
import sys
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from src.generation.confidence import assess_answer, enforce_rejection
from src.generation.llm_interface import DeepSeekLLM
from src.generation.local_answer import format_local_answer, generate_local_answer
from src.generation.prompt_builder import build_context, build_user_prompt
from src.indexing import build_index_for_pdf
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.index_store import IndexBundle
from src.retrieval.reranker import BGEReranker
from src.utils.config import PROJECT_ROOT
from src.utils.file_utils import ensure_dir


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
INDEX_DIR = PROJECT_ROOT / "data" / "index"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_QUESTION_CHARS = 4000
INDEX_BUILD_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()


def _safe_filename(filename: str) -> str:
    """把上传文件名转换为安全文件名。"""
    name = Path(filename).name.strip().replace(" ", "_")
    name = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]", "_", name)
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name or "uploaded.pdf"


def _validate_pdf_upload(data: bytes, *, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
    """在解析前拒绝空文件、超限文件和明显非 PDF 内容。"""
    if not data:
        raise ValueError("PDF 文件不能为空")
    if len(data) > max_bytes:
        raise ValueError(f"PDF 大小上限为 {max_bytes // (1024 * 1024)} MB")
    if not data.lstrip().startswith(b"%PDF-"):
        raise ValueError("上传内容不是有效的 PDF 格式")


def _storage_filename(filename: str, data: bytes, *, include_images: bool = True) -> str:
    """用安全文件名、内容摘要和索引模式生成稳定且抗冲突的文档 ID。"""
    safe = _safe_filename(filename)
    digest = hashlib.sha256(data).hexdigest()[:12]
    mode = "multimodal" if include_images else "text-only"
    return f"{Path(safe).stem}-{digest}-{mode}.pdf"


def _is_within(path: Path, root: Path) -> bool:
    """使用路径语义检查包含关系，避免字符串前缀绕过。"""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _validate_index_dir(path: Path | str, *, index_root: Path = INDEX_DIR) -> Path:
    """只允许加载受管索引根目录下结构完整的索引。"""
    candidate = Path(path).resolve()
    root = index_root.resolve()
    if candidate == root or not _is_within(candidate, root):
        raise ValueError("索引目录必须位于受管索引根目录中")
    required = (
        candidate / "text" / "text.index",
        candidate / "text" / "text_meta.json",
        candidate / "image" / "image_meta.json",
        candidate / "bm25" / "bm25_meta.json",
    )
    if not candidate.is_dir() or not all(item.is_file() for item in required):
        raise ValueError("索引目录不存在或结构不完整")
    return candidate


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


def _parse_multipart(body: bytes, content_type: str) -> dict[str, dict[str, Any]]:
    """解析浏览器上传的 multipart/form-data。只实现本项目需要的文件/字段解析。"""
    match = re.search(r"boundary=(?P<boundary>[^;]+)", content_type)
    if not match:
        raise ValueError("缺少 multipart boundary")
    boundary = match.group("boundary").strip().strip('"').encode("utf-8")
    delimiter = b"--" + boundary
    parts: dict[str, dict[str, Any]] = {}

    for raw_part in body.split(delimiter):
        raw_part = raw_part.strip()
        if not raw_part or raw_part == b"--":
            continue
        if raw_part.endswith(b"--"):
            raw_part = raw_part[:-2].strip()
        header_blob, sep, data = raw_part.partition(b"\r\n\r\n")
        if not sep:
            continue
        data = data.rstrip(b"\r\n")
        headers = header_blob.decode("utf-8", errors="replace").split("\r\n")
        disposition = next((h for h in headers if h.lower().startswith("content-disposition:")), "")
        name_match = re.search(r'name="([^"]+)"', disposition)
        if not name_match:
            continue
        field_name = name_match.group(1)
        filename_match = re.search(r'filename="([^"]*)"', disposition)
        filename = filename_match.group(1) if filename_match else None
        parts[field_name] = {"filename": filename, "data": data}
    return parts


def _document_options() -> list[dict[str, str]]:
    """列出已有索引文档。"""
    if not INDEX_DIR.exists():
        return []
    docs: list[dict[str, str]] = []
    for path in sorted(INDEX_DIR.iterdir()):
        if not path.is_dir():
            continue
        if (path / "text" / "text.index").exists() and (path / "bm25" / "bm25_meta.json").exists():
            docs.append({"doc_id": path.name, "index_dir": str(path)})
    return docs


def _relative_artifact(path: Path | str | None) -> str | None:
    if path is None:
        return None
    try:
        p = Path(path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>学术论文多模态 RAG 问答系统</title>
  <style>
    :root {
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #17202a;
      --muted: #687385;
      --line: #d9dee7;
      --accent: #1f6feb;
      --accent-dark: #174ea6;
      --ok: #0f766e;
      --warn: #9a3412;
      --err: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      padding: 18px 28px 14px;
      background: #111827;
      color: #fff;
      border-bottom: 1px solid #0b1220;
    }
    h1 {
      margin: 0;
      font-size: 22px;
      font-weight: 650;
      letter-spacing: 0;
    }
    header p {
      margin: 6px 0 0;
      color: #cbd5e1;
      font-size: 14px;
    }
    main {
      display: grid;
      grid-template-columns: minmax(300px, 390px) minmax(0, 1fr);
      gap: 16px;
      padding: 16px;
      max-width: 1420px;
      margin: 0 auto;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }
    h2 {
      margin: 0 0 12px;
      font-size: 16px;
      font-weight: 650;
    }
    label {
      display: block;
      margin: 12px 0 6px;
      font-size: 13px;
      color: var(--muted);
    }
    input[type="file"], select, textarea, input[type="number"] {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      padding: 9px 10px;
      font-size: 14px;
    }
    textarea {
      min-height: 106px;
      resize: vertical;
      line-height: 1.55;
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    .checks {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin: 12px 0;
      font-size: 13px;
      color: var(--muted);
    }
    .checks label {
      margin: 0;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    button {
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: white;
      padding: 10px 13px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }
    button.secondary {
      background: #e5e7eb;
      color: #111827;
    }
    button:hover { background: var(--accent-dark); }
    button.secondary:hover { background: #d1d5db; }
    button:disabled {
      opacity: .55;
      cursor: not-allowed;
    }
    .actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 12px;
    }
    .status {
      min-height: 22px;
      margin-top: 10px;
      font-size: 13px;
      color: var(--muted);
      white-space: pre-wrap;
    }
    .status.ok { color: var(--ok); }
    .status.warn { color: var(--warn); }
    .status.err { color: var(--err); }
    .answer {
      min-height: 300px;
      white-space: pre-wrap;
      line-height: 1.62;
      font-size: 14px;
      background: #fbfcfe;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
    }
    .meta {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-top: 12px;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: #fbfcfe;
    }
    .metric strong {
      display: block;
      font-size: 18px;
      margin-top: 4px;
    }
    .sources {
      margin-top: 14px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 10px;
    }
    .source {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      padding: 10px;
      font-size: 13px;
      color: var(--muted);
    }
    .source img {
      display: block;
      max-width: 100%;
      margin-top: 8px;
      border: 1px solid var(--line);
      border-radius: 6px;
    }
    code {
      color: #374151;
      background: #eef2f7;
      padding: 1px 4px;
      border-radius: 4px;
    }
    @media (max-width: 860px) {
      main { grid-template-columns: 1fr; }
      .meta { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
  </style>
</head>
<body>
  <header>
    <h1>学术论文多模态 RAG 问答系统</h1>
    <p>上传 PDF 论文，构建文本/图片/BM25 索引，然后基于 DeepSeek 或本地抽取模式问答。</p>
  </header>

  <main>
    <section>
      <h2>1. 上传与索引</h2>
      <form id="uploadForm">
        <label for="pdf">PDF 学术文档</label>
        <input id="pdf" name="pdf" type="file" accept="application/pdf,.pdf" required />
        <div class="checks">
          <label><input type="checkbox" id="includeImages" checked /> 构建图片索引</label>
        </div>
        <div class="actions">
          <button type="submit" id="uploadBtn">上传并构建索引</button>
          <button type="button" class="secondary" id="refreshBtn">刷新文档</button>
        </div>
      </form>
      <div id="uploadStatus" class="status"></div>

      <h2 style="margin-top:22px;">2. 选择文档</h2>
      <label for="docSelect">已构建索引</label>
      <select id="docSelect"></select>
      <div class="meta" id="docMeta"></div>
    </section>

    <section>
      <h2>3. 论文问答</h2>
      <label for="question">问题</label>
      <textarea id="question">What is the Transformer architecture?</textarea>
      <div class="row">
        <div>
          <label for="mode">回答模式</label>
          <select id="mode">
            <option value="llm">DeepSeek 生成</option>
            <option value="local">本地抽取式回答</option>
            <option value="dry_run">只显示检索上下文</option>
          </select>
        </div>
        <div>
          <label for="topK">Top-K 文本</label>
          <input id="topK" type="number" min="1" max="12" value="5" />
        </div>
      </div>
      <div class="checks">
        <label><input type="checkbox" id="useReranker" /> 启用 reranker</label>
      </div>
      <div class="actions">
        <button id="askBtn">提问</button>
        <button class="secondary" id="clearBtn">清空结果</button>
      </div>
      <div id="askStatus" class="status"></div>

      <h2 style="margin-top:22px;">回答</h2>
      <div id="answer" class="answer">等待提问...</div>
      <div id="sources" class="sources"></div>
    </section>
  </main>

  <script>
    const docSelect = document.getElementById('docSelect');
    const uploadStatus = document.getElementById('uploadStatus');
    const askStatus = document.getElementById('askStatus');
    const answerBox = document.getElementById('answer');
    const sourcesBox = document.getElementById('sources');
    const docMeta = document.getElementById('docMeta');

    function setStatus(el, text, kind = '') {
      el.className = 'status ' + kind;
      el.textContent = text;
    }

    function escapeHtml(value) {
      return String(value ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
    }

    function metric(label, value) {
      return `<div class="metric"><span>${label}</span><strong>${value ?? '-'}</strong></div>`;
    }

    async function refreshDocs() {
      const res = await fetch('/api/documents');
      const data = await res.json();
      docSelect.innerHTML = '';
      if (!data.documents.length) {
        docSelect.innerHTML = '<option value="">暂无索引，请先上传 PDF</option>';
        docMeta.innerHTML = '';
        return;
      }
      for (const doc of data.documents) {
        const opt = document.createElement('option');
        opt.value = doc.index_dir;
        opt.textContent = doc.doc_id;
        docSelect.appendChild(opt);
      }
      docMeta.innerHTML = metric('索引数', data.documents.length);
    }

    document.getElementById('refreshBtn').addEventListener('click', refreshDocs);

    document.getElementById('uploadForm').addEventListener('submit', async (event) => {
      event.preventDefault();
      const fileInput = document.getElementById('pdf');
      if (!fileInput.files.length) return;
      const form = new FormData();
      form.append('pdf', fileInput.files[0]);
      form.append('include_images', document.getElementById('includeImages').checked ? '1' : '0');
      setStatus(uploadStatus, '正在上传并构建索引，首次加载模型可能需要较久...');
      document.getElementById('uploadBtn').disabled = true;
      try {
        const res = await fetch('/api/upload', { method: 'POST', body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '上传失败');
        setStatus(uploadStatus, `索引完成：${data.doc_id}`, 'ok');
        const buildMetrics =
          metric('页数', data.page_count) +
          metric('文本块', data.text_block_count) +
          metric('图片', data.figure_count) +
          metric('表格/公式', `${data.table_count}/${data.formula_count}`);
        await refreshDocs();
        docSelect.value = data.index_dir;
        // refreshDocs 会显示索引总数；上传完成后恢复本次文档的详细构建统计。
        docMeta.innerHTML = buildMetrics;
      } catch (err) {
        setStatus(uploadStatus, err.message, 'err');
      } finally {
        document.getElementById('uploadBtn').disabled = false;
      }
    });

    document.getElementById('askBtn').addEventListener('click', async () => {
      const indexDir = docSelect.value;
      if (!indexDir) {
        setStatus(askStatus, '请先上传 PDF 或选择一个已有索引。', 'warn');
        return;
      }
      const payload = {
        index_dir: indexDir,
        question: document.getElementById('question').value.trim(),
        mode: document.getElementById('mode').value,
        top_k: Number(document.getElementById('topK').value || 5),
        reranker: document.getElementById('useReranker').checked
      };
      if (!payload.question) {
        setStatus(askStatus, '请输入问题。', 'warn');
        return;
      }
      setStatus(askStatus, '正在检索并生成回答...');
      answerBox.textContent = '处理中...';
      sourcesBox.innerHTML = '';
      document.getElementById('askBtn').disabled = true;
      try {
        const res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || '问答失败');
        answerBox.textContent = data.answer;
        setStatus(askStatus, data.confidence ? `confidence: ${data.confidence}` : '完成', 'ok');
        sourcesBox.innerHTML = (data.figures || []).map((fig) => {
          const figureId = escapeHtml(fig.figure_id);
          const imageUrl = escapeHtml(fig.image_url);
          const img = imageUrl ? `<img src="${imageUrl}" alt="${figureId}">` : '';
          return `<div class="source"><strong>${figureId}</strong><br>第 ${escapeHtml(fig.page)} 页<br>${escapeHtml(fig.caption)}<br><code>${escapeHtml(fig.image_path)}</code>${img}</div>`;
        }).join('');
      } catch (err) {
        answerBox.textContent = '';
        setStatus(askStatus, err.message, 'err');
      } finally {
        document.getElementById('askBtn').disabled = false;
      }
    });

    document.getElementById('clearBtn').addEventListener('click', () => {
      answerBox.textContent = '等待提问...';
      sourcesBox.innerHTML = '';
      setStatus(askStatus, '');
    });

    refreshDocs().catch((err) => setStatus(uploadStatus, err.message, 'err'));
  </script>
</body>
</html>
"""


class RAGRequestHandler(BaseHTTPRequestHandler):
    """RAG Web 请求处理器。"""

    server_version = "RAGWeb/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[web] {self.address_string()} - {fmt % args}")

    def _send_bytes(self, body: bytes, *, status: int = 200, content_type: str = "text/plain; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, text: str, *, status: int = 200, content_type: str = "text/html; charset=utf-8") -> None:
        self._send_bytes(text.encode("utf-8"), status=status, content_type=content_type)

    def _send_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=_json_default).encode("utf-8")
        self._send_bytes(body, status=status, content_type="application/json; charset=utf-8")

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("无效的 Content-Length") from exc
        if length < 0 or length > MAX_UPLOAD_BYTES + 1024 * 1024:
            raise ValueError("请求体超过允许大小")
        return self.rfile.read(length)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_text(HTML_PAGE)
            return
        if parsed.path == "/favicon.ico":
            # 浏览器会自动请求站点图标；当前 Demo 没有图标资源，返回空响应避免无意义的 404。
            self._send_bytes(b"", status=HTTPStatus.NO_CONTENT, content_type="image/x-icon")
            return
        if parsed.path == "/api/documents":
            self._send_json({"documents": _document_options()})
            return
        if parsed.path == "/artifact":
            self._serve_artifact(parsed.query)
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/upload":
                self._handle_upload()
                return
            if parsed.path == "/api/ask":
                self._handle_ask()
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception:
            traceback.print_exc()
            self._send_json({"error": "服务器处理请求失败"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_upload(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        parts = _parse_multipart(self._read_body(), content_type)
        file_part = parts.get("pdf")
        if not file_part or not file_part.get("data"):
            raise ValueError("没有收到 PDF 文件")
        include_images = parts.get("include_images", {}).get("data", b"1").decode("utf-8", errors="ignore") != "0"
        pdf_data = file_part["data"]
        _validate_pdf_upload(pdf_data)
        filename = _storage_filename(
            file_part.get("filename") or "uploaded.pdf",
            pdf_data,
            include_images=include_images,
        )
        pdf_path = ensure_dir(UPLOAD_DIR) / filename
        pdf_path.write_bytes(pdf_data)

        with INDEX_BUILD_LOCK:
            result = build_index_for_pdf(
                pdf_path,
                processed_root=PROCESSED_DIR,
                index_root=INDEX_DIR,
                include_images=include_images,
            )
        self._send_json(
            {
                "doc_id": result.pdf_path.stem,
                "pdf_path": result.pdf_path,
                "index_dir": result.index_dir,
                "processed_dir": result.processed_dir,
                "page_count": result.page_count,
                "text_block_count": result.text_block_count,
                "figure_count": result.figure_count,
                "table_count": result.table_count,
                "formula_count": result.formula_count,
                "chunk_count": result.chunk_count,
            }
        )

    def _handle_ask(self) -> None:
        data = json.loads(self._read_body().decode("utf-8"))
        index_dir = _validate_index_dir(data.get("index_dir", ""))
        question = str(data.get("question", "")).strip()
        mode = str(data.get("mode", "llm"))
        top_k = int(data.get("top_k", 5))
        use_reranker = bool(data.get("reranker", False))
        if not question:
            raise ValueError("问题不能为空")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"问题长度不能超过 {MAX_QUESTION_CHARS} 个字符")
        if mode not in {"llm", "local", "dry_run"}:
            raise ValueError("不支持的回答模式")
        if not 1 <= top_k <= 12:
            raise ValueError("top_k 必须在 1 到 12 之间")

        with INFERENCE_LOCK:
            bundle = IndexBundle.load(index_dir)
            reranker = BGEReranker() if use_reranker else None
            retriever = HybridRetriever(bundle, reranker=reranker)
            result = retriever.search(question, final_k=top_k, use_reranker=use_reranker)
        figures = [hit.payload for hit in result.image_hits if hit.payload is not None]

        if mode == "dry_run":
            answer = build_context(result.reranked_chunks, figures)
            confidence = None
            reject = False
        elif mode == "local":
            local_answer = generate_local_answer(question, result.reranked_chunks, figures)
            answer = format_local_answer(local_answer)
            confidence = local_answer.confidence
            reject = confidence == "low"
            if reject:
                answer = enforce_rejection(
                    answer,
                    assess_answer("confidence: low"),
                )
        else:
            prompt = build_user_prompt(question, result.reranked_chunks, figures)
            answer = DeepSeekLLM().generate(prompt)
            decision = assess_answer(answer)
            confidence = decision.label
            reject = decision.should_reject
            answer = enforce_rejection(answer, decision)

        figure_payload = []
        for fig in figures:
            rel_path = _relative_artifact(fig.image_path)
            figure_payload.append(
                {
                    "figure_id": fig.figure_id,
                    "page": fig.page,
                    "caption": fig.caption,
                    "image_path": rel_path,
                    "image_url": f"/artifact?path={rel_path}" if rel_path else None,
                }
            )

        self._send_json(
            {
                "answer": answer,
                "confidence": confidence,
                "reject": reject,
                "figures": figure_payload,
                "text_sources": [
                    {"chunk_id": chunk.chunk_id, "page": chunk.page, "preview": chunk.text[:280]}
                    for chunk in result.reranked_chunks
                ],
            }
        )

    def _serve_artifact(self, query: str) -> None:
        params = parse_qs(query)
        raw_path = params.get("path", [""])[0]
        rel_path = unquote(raw_path)
        target = (PROJECT_ROOT / rel_path).resolve()
        allowed_roots = [
            (PROJECT_ROOT / "data" / "processed").resolve(),
            (PROJECT_ROOT / "data" / "uploads").resolve(),
        ]
        if not any(_is_within(target, root) for root in allowed_roots):
            self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
            return
        if not target.exists() or not target.is_file():
            self._send_json({"error": "File not found"}, status=HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self._send_bytes(target.read_bytes(), content_type=content_type)


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    ensure_dir(UPLOAD_DIR)
    ensure_dir(INDEX_DIR)
    server = ThreadingHTTPServer((host, port), RAGRequestHandler)
    print(f"[web] RAG Web app running at http://{host}:{port}")
    print("[web] Press Ctrl+C to stop.")
    server.serve_forever()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="学术论文多模态 RAG Web 前端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    run(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
