import csv
import io
import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class ChildChunk:
    id: str
    parent_id: str
    content: str
    bounding_box: Optional[List[float]] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParentBlock:
    id: str
    content: str
    file_hash: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    children: List[ChildChunk] = field(default_factory=list)


class HierarchicalChunkingEngine:
    """
    Semantic & Hierarchical Chunking Pipeline.
    - Context-preserving splitters (Markdown breadcrumbs, tabular row preservation, language-aware code splitting).
    - Produces high-precision leaf child chunks linked to larger parent context blocks.
    - Defaults are loaded from config.settings (.env driven).
    """

    def __init__(
        self,
        parent_chunk_size: Optional[int] = None,
        parent_chunk_overlap: Optional[int] = None,
        child_chunk_size: Optional[int] = None,
        child_chunk_overlap: Optional[int] = None,
        tabular_parent_rows: Optional[int] = None,
        tabular_child_rows: Optional[int] = None,
    ):
        self.parent_chunk_size = parent_chunk_size if parent_chunk_size is not None else settings.parent_chunk_size
        self.parent_chunk_overlap = (
            parent_chunk_overlap if parent_chunk_overlap is not None else settings.parent_chunk_overlap
        )
        self.child_chunk_size = child_chunk_size if child_chunk_size is not None else settings.child_chunk_size
        self.child_chunk_overlap = (
            child_chunk_overlap if child_chunk_overlap is not None else settings.child_chunk_overlap
        )
        self.tabular_parent_rows = (
            tabular_parent_rows if tabular_parent_rows is not None else settings.tabular_parent_rows
        )
        self.tabular_child_rows = tabular_child_rows if tabular_child_rows is not None else settings.tabular_child_rows

        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.child_chunk_size,
            chunk_overlap=self.child_chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_markdown(self, content: str, file_hash: str, source: str) -> List[ParentBlock]:
        """Hierarchical Markdown splitting with contextual header breadcrumbs."""
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
        sections = md_splitter.split_text(content)

        parent_blocks: List[ParentBlock] = []
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.parent_chunk_overlap,
        )

        for section in sections:
            h1 = section.metadata.get("Header 1", "")
            h2 = section.metadata.get("Header 2", "")
            h3 = section.metadata.get("Header 3", "")
            breadcrumbs = " > ".join(filter(None, [h1, h2, h3]))

            header_prefix = f"[Context: {breadcrumbs}]\n" if breadcrumbs else ""
            section_text = header_prefix + section.page_content

            for parent_text in parent_splitter.split_text(section_text):
                parent_id = str(uuid.uuid4())
                parent_block = ParentBlock(
                    id=parent_id,
                    content=parent_text,
                    file_hash=file_hash,
                    metadata={"source": source, "breadcrumbs": breadcrumbs, "type": "markdown"},
                )
                for c_text in self.child_splitter.split_text(parent_text):
                    parent_block.children.append(
                        ChildChunk(
                            id=str(uuid.uuid4()),
                            parent_id=parent_id,
                            content=c_text,
                            metadata={"source": source, "breadcrumbs": breadcrumbs, "type": "markdown"},
                        )
                    )
                parent_blocks.append(parent_block)

        return parent_blocks

    def split_tabular_csv(self, content: str, file_hash: str, source: str) -> List[ParentBlock]:
        """Parses CSV datasets into discrete Markdown row strings to prevent row truncation."""
        reader = csv.reader(io.StringIO(content))
        rows = list(reader)
        if not rows:
            return []

        header = rows[0]
        records: List[str] = []
        for row in rows[1:]:
            record_str = " | ".join(
                f"{h}: {val.strip()}" for h, val in zip(header, row) if val.strip()
            )
            if record_str:
                records.append(record_str)

        parent_blocks: List[ParentBlock] = []
        dataset_name = os.path.basename(source)

        for i in range(0, len(records), self.tabular_parent_rows):
            batch = records[i : i + self.tabular_parent_rows]
            parent_text = f"Dataset: {dataset_name}\n" + "\n".join(batch)
            parent_id = str(uuid.uuid4())

            parent_block = ParentBlock(
                id=parent_id,
                content=parent_text,
                file_hash=file_hash,
                metadata={"source": source, "type": "tabular", "row_range": f"{i}-{i + len(batch)}"},
            )

            for j in range(0, len(batch), self.tabular_child_rows):
                sub_records = batch[j : j + self.tabular_child_rows]
                child_text = f"Records ({dataset_name}):\n" + "\n".join(sub_records)
                parent_block.children.append(
                    ChildChunk(
                        id=str(uuid.uuid4()),
                        parent_id=parent_id,
                        content=child_text,
                        metadata={"source": source, "type": "tabular_row"},
                    )
                )

            parent_blocks.append(parent_block)

        return parent_blocks

    def split_code(self, content: str, ext: str, file_hash: str, source: str) -> List[ParentBlock]:
        """Language-aware code splitting preserving imports, classes, and functions."""
        lang_map = {
            ".py": Language.PYTHON,
            ".js": Language.JS,
            ".ts": Language.TS,
            ".html": Language.HTML,
            ".css": Language.CSS,
        }
        lang = lang_map.get(ext, Language.PYTHON)

        parent_code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang,
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.parent_chunk_overlap,
        )
        child_code_splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang,
            chunk_size=self.child_chunk_size,
            chunk_overlap=self.child_chunk_overlap,
        )

        parent_blocks: List[ParentBlock] = []
        for p_text in parent_code_splitter.split_text(content):
            parent_id = str(uuid.uuid4())
            parent_block = ParentBlock(
                id=parent_id,
                content=p_text,
                file_hash=file_hash,
                metadata={"source": source, "type": "code", "lang": ext},
            )
            for c_text in child_code_splitter.split_text(p_text):
                parent_block.children.append(
                    ChildChunk(
                        id=str(uuid.uuid4()),
                        parent_id=parent_id,
                        content=c_text,
                        metadata={"source": source, "type": "code", "lang": ext},
                    )
                )
            parent_blocks.append(parent_block)

        return parent_blocks

    def split_generic_text(
        self,
        content: str,
        file_hash: str,
        source: str,
        bboxes: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ParentBlock]:
        """Splits generic text or document pages into hierarchical blocks."""
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.parent_chunk_overlap,
        )
        parent_blocks: List[ParentBlock] = []

        for p_text in parent_splitter.split_text(content):
            parent_id = str(uuid.uuid4())
            parent_block = ParentBlock(
                id=parent_id,
                content=p_text,
                file_hash=file_hash,
                metadata={"source": source, "type": "document"},
            )
            for c_text in self.child_splitter.split_text(p_text):
                parent_block.children.append(
                    ChildChunk(
                        id=str(uuid.uuid4()),
                        parent_id=parent_id,
                        content=c_text,
                        bounding_box=bboxes[0]["bbox"] if bboxes else None,
                        metadata={"source": source, "type": "document"},
                    )
                )
            parent_blocks.append(parent_block)

        return parent_blocks
