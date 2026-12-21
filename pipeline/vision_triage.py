import base64
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import fitz  # PyMuPDF
from openai import OpenAI

from config import settings
from storage.blob_store import blob_store

logger = logging.getLogger(__name__)


@dataclass
class TriagePageResult:
    page_number: int
    content: str
    is_visual_heavy: bool
    bounding_boxes: List[Dict[str, Any]] = field(default_factory=list)
    image_uri: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentVisionTriageEngine:
    """
    Visual Triage & Layout Analysis Engine for PDFs.
    Fast-paths text-dense pages programmatically and rasterizes complex visual/table
    pages at high DPI for vision-language model (VLM) extraction.
    """

    def __init__(
        self,
        high_dpi: Optional[int] = None,
        min_text_chars: Optional[int] = None,
        max_images: Optional[int] = None,
        max_drawings: Optional[int] = None,
        vision_model: Optional[str] = None,
    ):
        self.high_dpi = high_dpi if high_dpi is not None else settings.pdf_triage_high_dpi
        self.min_text_chars = (
            min_text_chars if min_text_chars is not None else settings.pdf_triage_min_text_chars
        )
        self.max_images = max_images if max_images is not None else settings.pdf_triage_max_images
        self.max_drawings = max_drawings if max_drawings is not None else settings.pdf_triage_max_drawings
        self.vision_model = vision_model or settings.vision_model
        self.client = OpenAI()

    def triage_pdf(self, pdf_path_or_bytes: Union[str, bytes, bytearray], file_hash: str) -> List[TriagePageResult]:
        """Processes a PDF page-by-page through layout triage."""
        if isinstance(pdf_path_or_bytes, (bytes, bytearray)):
            doc = fitz.open(stream=pdf_path_or_bytes, filetype="pdf")
        else:
            doc = fitz.open(pdf_path_or_bytes)

        results: List[TriagePageResult] = []

        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1

                text = page.get_text("text").strip()
                images = page.get_images()
                drawings = page.get_drawings()

                is_text_heavy = (
                    len(text) >= self.min_text_chars
                    and len(images) <= self.max_images
                    and len(drawings) < self.max_drawings
                )

                if is_text_heavy:
                    results.append(
                        TriagePageResult(
                            page_number=page_num,
                            content=text,
                            is_visual_heavy=False,
                            bounding_boxes=[{"type": "text_block", "bbox": [0.0, 0.0, 1.0, 1.0]}],
                            metadata={"extraction_mode": "programmatic_text", "char_count": len(text)},
                        )
                    )
                else:
                    zoom = self.high_dpi / 72.0
                    mat = fitz.Matrix(zoom, zoom)
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    img_bytes = pix.tobytes("jpeg")

                    image_obj_name = f"tiles/{file_hash}/page_{page_num}_{self.high_dpi}dpi.jpg"
                    img_uri = blob_store.upload_bytes(img_bytes, image_obj_name, content_type="image/jpeg")

                    vlm_text, bboxes = self._extract_visual_page(img_bytes, text, page_num)
                    combined_content = vlm_text if vlm_text else text
                    results.append(
                        TriagePageResult(
                            page_number=page_num,
                            content=combined_content,
                            is_visual_heavy=True,
                            bounding_boxes=bboxes,
                            image_uri=img_uri,
                            metadata={
                                "extraction_mode": "vlm_high_dpi",
                                "image_count": len(images),
                                "drawing_count": len(drawings),
                            },
                        )
                    )
        finally:
            doc.close()

        return results

    def _extract_visual_page(self, img_bytes: bytes, raw_text: str, page_num: int) -> Tuple[str, List[Dict[str, Any]]]:
        """Sends a high-DPI page render to the configured vision model for OCR and table extraction."""
        b64_img = base64.b64encode(img_bytes).decode("utf-8")

        prompt = (
            "Analyze this high-DPI document page containing complex layouts, tables, or figures.\n"
            "1. Transcribe all text, preserving tabular markdown structure for tables.\n"
            "2. Identify key graphical elements (tables, diagrams, charts, header blocks).\n"
            "3. Provide normalized bounding boxes [ymin, xmin, ymax, xmax] scaled 0.0 to 1.0 for each detected region.\n"
            "Output your transcription clearly."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                        ],
                    }
                ],
                max_tokens=1500,
                temperature=0.1,
            )
            extracted_text = (response.choices[0].message.content or "").strip()
            bboxes = [{"type": "visual_page", "bbox": [0.0, 0.0, 1.0, 1.0], "page": page_num}]
            return extracted_text, bboxes
        except Exception as exc:
            logger.error("VLM extraction failed on page %s: %s", page_num, exc)
            return raw_text, [{"type": "fallback_text", "bbox": [0.0, 0.0, 1.0, 1.0], "page": page_num}]
