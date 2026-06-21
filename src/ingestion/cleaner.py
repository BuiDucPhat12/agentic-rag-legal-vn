"""Làm sạch HTML văn bản pháp luật: bảng -> markdown, strip tag, chuẩn hóa.

Giữ cấu trúc bảng (mức phạt, danh mục) bằng markdownify thay vì .get_text() thô.
"""
import re
import unicodedata

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from markdownify import markdownify

_MULTI_NL = re.compile(r"\n{3,}")
_TRAIL_WS = re.compile(r"[ \t]+\n")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _TRAIL_WS.sub("\n", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def clean_html(raw: str) -> str:
    if not raw or ("<" not in raw):
        return _normalize(raw or "")
    soup = BeautifulSoup(raw, "lxml")
    # Bảng -> markdown (giữ cột); phần còn lại -> text giữ xuống dòng
    for table in soup.find_all("table"):
        md = markdownify(str(table)).strip()
        table.replace_with("\n" + md + "\n")
    text = soup.get_text(separator="\n")
    return _normalize(text)


def clean_documents(docs: list[Document]) -> list[Document]:
    out = []
    for d in docs:
        cleaned = clean_html(d.page_content)
        if cleaned:
            out.append(Document(page_content=cleaned, metadata=d.metadata))
    return out
