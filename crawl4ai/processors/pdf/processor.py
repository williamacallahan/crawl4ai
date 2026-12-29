import html as html_lib
import logging
import re
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from time import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
import base64
import tempfile
from .utils import *
from .utils import (
    apply_png_predictor,
    clean_pdf_text,
    clean_pdf_text_to_html,
)

# Remove direct pypdf imports from the top
# import pypdf
# from pypdf import PdfReader

logger = logging.getLogger(__name__)

# Single owner for remote/server PDF resource bounds.
DEFAULT_MAX_PDF_BYTES = 100 * 1024 * 1024  # 100 MiB
DEFAULT_MAX_PDF_PAGES = 2000


def has_pdf_inspector() -> bool:
    """Return True when the optional pdf-inspector native extension is importable."""
    try:
        import pdf_inspector  # noqa: F401
        return True
    except ImportError:
        return False


def _derive_pdf_type(
    page_count: int,
    pages_needing_ocr: List[int],
    ocr_reasons_by_page: Dict[int, List[str]],
) -> str:
    """Derive a pdf-inspector-compatible pdf_type from OcrPdfResult without holding the GIL."""
    if not pages_needing_ocr:
        return "text_based"
    if page_count > 0 and len(pages_needing_ocr) < page_count:
        return "mixed"
    all_reasons = {reason for reasons in ocr_reasons_by_page.values() for reason in reasons}
    if "scanned" in all_reasons:
        return "scanned"
    return "image_based"


def _cap_page_numbers(
    page_numbers: Optional[List[int]],
    max_pdf_pages: Optional[int],
) -> Optional[List[int]]:
    """Cap caller-supplied 1-indexed page numbers without invoking GIL-bound pypdf."""
    if not page_numbers:
        return None
    if max_pdf_pages is None or max_pdf_pages <= 0:
        return list(page_numbers)
    return [page for page in page_numbers if page >= 1][:max_pdf_pages]


def extract_pdf_bytes_with_inspector(
    data: bytes,
    *,
    max_pdf_bytes: int = DEFAULT_MAX_PDF_BYTES,
    max_pdf_pages: Optional[int] = DEFAULT_MAX_PDF_PAGES,
    page_numbers: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Extract Markdown and OCR diagnostics from PDF bytes without holding the GIL.

    Always calls ``process_pdf_with_ocr_bytes(..., mode="off", offline=True)``
    because ``process_pdf_bytes`` and ``classify_pdf_bytes`` hold the Python GIL
    in pdf-inspector 1.27.2. We intentionally do not invoke pure-Python
    ``pypdf.PdfReader`` here because 16 concurrent calls contend on the GIL
    (509-1292 ms event-loop jitter). ``OcrPdfResult`` does not expose
    ``FontCMapGaps``, so ``cmap_gaps`` is reported as ``None``.
    """
    if len(data) > max_pdf_bytes:
        raise ValueError(f"PDF exceeds max_pdf_bytes ({max_pdf_bytes} bytes)")

    import pdf_inspector

    capped_pages = _cap_page_numbers(page_numbers, max_pdf_pages)
    start = time()
    result = pdf_inspector.process_pdf_with_ocr_bytes(
        data,
        mode="off",
        offline=True,
        page_numbers=capped_pages,
    )
    elapsed = time() - start

    pages_needing_ocr = list(result.pages_recommended_for_ocr)
    ocr_reasons_by_page = {
        int(entry.page): list(entry.reasons) for entry in result.ocr_reasons_by_page
    }
    pages: List[PDFPage] = []
    for page in result.pages:
        if max_pdf_pages is not None and max_pdf_pages > 0 and len(pages) >= max_pdf_pages:
            break
        escaped_md = html_lib.escape(page.markdown)
        pages.append(
            PDFPage(
                page_number=int(page.page_number),
                raw_text=page.markdown,
                markdown=page.markdown,
                html=f"<pre>{escaped_md}</pre>",
            )
        )

    page_count = int(result.page_count)
    effective_markdown = (
        "\n\n".join(p.markdown for p in pages)
        if max_pdf_pages is not None and max_pdf_pages > 0 and page_count > max_pdf_pages
        else result.markdown
    )
    metadata: Dict[str, Any] = {
        "pdf_type": _derive_pdf_type(len(pages) or page_count, pages_needing_ocr, ocr_reasons_by_page),
        "page_count": page_count,
        "pages": page_count,
        "pages_needing_ocr": pages_needing_ocr,
        "ocr_reasons_by_page": ocr_reasons_by_page,
        "cmap_gaps": None,
        "pages_with_tables": list(result.pages_with_tables),
        "pages_with_columns": list(result.pages_with_columns),
        "is_complex": bool(result.is_complex),
        "file_size": len(data),
    }
    return {
        "markdown": effective_markdown,
        "pages": pages,
        "metadata": metadata,
        "processing_time": elapsed,
    }

@dataclass
class PDFMetadata:
    title: Optional[str] = None
    author: Optional[str] = None
    producer: Optional[str] = None
    created: Optional[datetime] = None
    modified: Optional[datetime] = None
    pages: int = 0
    encrypted: bool = False
    file_size: Optional[int] = None

@dataclass
class PDFPage:
    page_number: int
    raw_text: str = ""
    markdown: str = ""
    html: str = ""
    images: List[Dict] = field(default_factory=list)
    links: List[str] = field(default_factory=list)
    layout: List[Dict] = field(default_factory=list)

@dataclass
class PDFProcessResult:
    metadata: PDFMetadata
    pages: List[PDFPage]
    processing_time: float = 0.0
    version: str = "1.0"

class PDFProcessorStrategy(ABC):
    @abstractmethod
    def process(self, pdf_path: Path) -> PDFProcessResult:
        pass

class NaivePDFProcessorStrategy(PDFProcessorStrategy):
    def __init__(self, image_dpi: int = 144, image_quality: int = 85, extract_images: bool = True,
                 save_images_locally: bool = False, image_save_dir: Optional[Path] = None, batch_size: int = 4,
                 max_pages: Optional[int] = None):
        # Import check at initialization time
        try:
            import pypdf
        except ImportError:
            raise ImportError("pypdf is required for PDF processing. Install with 'pip install crawl4ai[pdf]'")
            
        self.image_dpi = image_dpi
        self.image_quality = image_quality
        self.extract_images = extract_images
        self.save_images_locally = save_images_locally
        self.image_save_dir = image_save_dir
        self.batch_size = batch_size
        # None means unbounded, which is the right default for a library caller
        # opening a file they chose. Callers accepting untrusted PDFs (the
        # Docker server) pass a cap so page count can't be used to burn CPU.
        self.max_pages = max_pages
        self._temp_dir = None

    def _page_limit(self, total_pages: int) -> int:
        """Number of pages to actually process, honouring max_pages."""
        if self.max_pages is None:
            return total_pages
        capped = min(total_pages, self.max_pages)
        if capped < total_pages:
            logger.warning(
                f"PDF has {total_pages} pages; processing first {capped} "
                f"(max_pages={self.max_pages})"
            )
        return capped

    def process(self, pdf_path: Path) -> PDFProcessResult:
        # Import inside method to allow dependency to be optional
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("pypdf is required for PDF processing. Install with 'pip install crawl4ai[pdf]'")
            
        start_time = time()
        result = PDFProcessResult(
            metadata=PDFMetadata(),
            pages=[],
            version="1.1"
        )
        _temp_dir = None

        try:
            with pdf_path.open('rb') as file:
                reader = PdfReader(file)
                result.metadata = self._extract_metadata(pdf_path, reader)
                
                # Handle image directory. Local variable, not shared instance
                # state, so concurrent ``process`` calls on one processor
                # instance cannot delete each other's temp directories.
                image_dir = None
                if self.extract_images and self.save_images_locally:
                    if self.image_save_dir:
                        image_dir = Path(self.image_save_dir)
                        image_dir.mkdir(exist_ok=True, parents=True)
                    else:
                        _temp_dir = tempfile.mkdtemp(prefix='pdf_images_')
                        image_dir = Path(_temp_dir)

                page_limit = self._page_limit(len(reader.pages))
                for page_num, page in enumerate(reader.pages):
                    if page_num >= page_limit:
                        break
                    pdf_page = self._process_page(page, image_dir, page_num + 1)
                    result.pages.append(pdf_page)

        except Exception as e:
            logger.error(f"Failed to process PDF: {str(e)}")
            raise
        finally:
            # Cleanup only this call's own temp directory.
            if _temp_dir is not None:
                import shutil
                shutil.rmtree(_temp_dir, ignore_errors=True)

        result.processing_time = time() - start_time
        return result

    def process_batch(self, pdf_path: Path) -> PDFProcessResult:
        """Like process() but processes PDF pages in parallel batches"""
        # Import inside method to allow dependency to be optional
        try:
            from pypdf import PdfReader
            import pypdf  # For type checking
        except ImportError:
            raise ImportError("pypdf is required for PDF processing. Install with 'pip install crawl4ai[pdf]'")
            
        import concurrent.futures
        import threading
        
        # Initialize pypdf thread support
        if not hasattr(threading.current_thread(), "_children"): 
            threading.current_thread()._children = set()
        
        start_time = time()
        result = PDFProcessResult(
            metadata=PDFMetadata(),
            pages=[],
            version="1.1" 
        )
        _temp_dir = None
        worker_handles = []
        handles_lock = threading.Lock()

        try:
            # Handle image directory setup.
            # The temp directory is tracked in a *local* variable so that
            # concurrent ``process_batch`` calls on the same processor instance
            # each clean up only their own directory. Stashing it on
            # ``self._temp_dir`` (the prior approach) let one call's ``finally``
            # ``shutil.rmtree`` another call's still-in-use directory, deleting
            # the victim's images mid-flight while leaking the owner's own dir.
            image_dir = None
            if self.extract_images and self.save_images_locally:
                if self.image_save_dir:
                    image_dir = Path(self.image_save_dir)
                    image_dir.mkdir(exist_ok=True, parents=True)
                else:
                    _temp_dir = tempfile.mkdtemp(prefix='pdf_images_')
                    image_dir = Path(_temp_dir)

            # Reuse one reader for metadata and single-worker runs; otherwise
            # keep at most one reader per worker thread instead of one per page.
            with pdf_path.open('rb') as main_file:
                main_reader = PdfReader(main_file)
                result.metadata = self._extract_metadata(pdf_path, main_reader)
                total_pages = self._page_limit(len(main_reader.pages))
                if total_pages == 0:
                    result.pages = []
                elif self.batch_size <= 1 or total_pages == 1:
                    result.pages = [
                        self._process_page(main_reader.pages[page_num], image_dir, page_num + 1)
                        for page_num in range(total_pages)
                    ]
                else:
                    worker_local = threading.local()

                    def get_worker_reader():
                        reader = getattr(worker_local, "reader", None)
                        if reader is None:
                            file_handle = pdf_path.open('rb')
                            try:
                                reader = PdfReader(file_handle)
                            except Exception:
                                file_handle.close()
                                raise
                            with handles_lock:
                                worker_handles.append(file_handle)
                            worker_local.reader = reader
                        return reader

                    def process_page_safely(page_num: int):
                        thread_reader = get_worker_reader()
                        page = thread_reader.pages[page_num]
                        return self._process_page(page, image_dir, page_num + 1)

                    worker_count = min(self.batch_size, total_pages)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
                        futures = [
                            (page_num + 1, executor.submit(process_page_safely, page_num))
                            for page_num in range(total_pages)
                        ]
                        result.pages = [None] * total_pages
                        for page_num, future in futures:
                            try:
                                result.pages[page_num - 1] = future.result()
                            except Exception as e:
                                logger.error(f"Failed to process page {page_num}: {str(e)}")
                                raise

        except Exception as e:
            logger.error(f"Failed to process PDF: {str(e)}")
            raise
        finally:
            for file_handle in worker_handles:
                try:
                    file_handle.close()
                except Exception:
                    pass
            # Cleanup temp directory if it was created. Only this call's own
            # temp directory is touched; ``ignore_errors=True`` keeps cleanup
            # robust if the directory was already removed by an external caller.
            if _temp_dir is not None:
                import shutil
                shutil.rmtree(_temp_dir, ignore_errors=True)

        result.processing_time = time() - start_time
        return result

    def _process_page(self, page, image_dir: Optional[Path], page_number: int) -> PDFPage:
        pdf_page = PDFPage(
            page_number=page_number,
        )

        # Text and font extraction
        def visitor_text(text, cm, tm, font_dict, font_size):
            pdf_page.raw_text += text
            pdf_page.layout.append({
                "type": "text",
                "text": text,
                "x": tm[4],
                "y": tm[5],
            })
        
        page.extract_text(visitor_text=visitor_text)

        # Image extraction
        if self.extract_images:
            pdf_page.images = self._extract_images(page, image_dir, page_number)

        # Link extraction
        pdf_page.links = self._extract_links(page)
        
        # Add markdown content
        pdf_page.markdown = clean_pdf_text(page_number, pdf_page.raw_text)
        pdf_page.html = clean_pdf_text_to_html(page_number, pdf_page.raw_text)

        return pdf_page

    def _extract_images(self, page, image_dir: Optional[Path], page_number: int) -> List[Dict]:
        # Import pypdf for type checking only when needed
        try:
            from pypdf.generic import IndirectObject
        except ImportError:
            raise ImportError("pypdf is required for PDF processing. Install with 'pip install crawl4ai[pdf]'")
            
        if not self.extract_images:
            return []

        images = []
        try:
            resources = page.get("/Resources")
            if resources:  # Check if resources exist
                resources = resources.get_object()  # Resolve IndirectObject
                if '/XObject' in resources:
                    xobjects = resources['/XObject'].get_object()
                    img_count = 0
                    for obj_name in xobjects:
                        xobj = xobjects[obj_name]
                        if hasattr(xobj, 'get_object') and callable(xobj.get_object):
                            xobj = xobj.get_object()
                            if xobj.get('/Subtype') == '/Image':
                                try:
                                    img_count += 1
                                    img_filename = f"page_{page_number}_img_{img_count}"
                                    data = xobj.get_data()
                                    filters = xobj.get('/Filter', [])
                                    if not isinstance(filters, list):
                                        filters = [filters]

                                    # Resolve IndirectObjects in properties
                                    width = xobj.get('/Width', 0)
                                    height = xobj.get('/Height', 0)
                                    color_space = xobj.get('/ColorSpace', '/DeviceRGB')
                                    if isinstance(color_space, IndirectObject):
                                        color_space = color_space.get_object()

                                    # Handle different image encodings
                                    success = False
                                    image_format = 'bin'
                                    image_data = None
                                    
                                    if '/FlateDecode' in filters:
                                        try:
                                            decode_parms = xobj.get('/DecodeParms', {})
                                            if isinstance(decode_parms, IndirectObject):
                                                decode_parms = decode_parms.get_object()
                                            
                                            predictor = decode_parms.get('/Predictor', 1)
                                            bits = xobj.get('/BitsPerComponent', 8)
                                            colors = 3 if color_space == '/DeviceRGB' else 1

                                            if predictor >= 10:
                                                data = apply_png_predictor(data, width, bits, colors)

                                            # Create PIL Image
                                            from PIL import Image
                                            mode = 'RGB' if color_space == '/DeviceRGB' else 'L'
                                            img = Image.frombytes(mode, (width, height), data)
                                            
                                            if self.save_images_locally:
                                                final_path = (image_dir / img_filename).with_suffix('.png')
                                                img.save(final_path)
                                                image_data = str(final_path)
                                            else:
                                                import io
                                                img_byte_arr = io.BytesIO()
                                                img.save(img_byte_arr, format='PNG')
                                                image_data = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
                                            
                                            success = True
                                            image_format = 'png'
                                        except Exception as e:
                                            logger.error(f"FlateDecode error: {str(e)}")

                                    elif '/DCTDecode' in filters:
                                        # JPEG image
                                        try:
                                            if self.save_images_locally:
                                                final_path = (image_dir / img_filename).with_suffix('.jpg')
                                                with open(final_path, 'wb') as f:
                                                    f.write(data)
                                                image_data = str(final_path)
                                            else:
                                                image_data = base64.b64encode(data).decode('utf-8')
                                            success = True
                                            image_format = 'jpeg'
                                        except Exception as e:
                                            logger.error(f"JPEG save error: {str(e)}")

                                    elif '/CCITTFaxDecode' in filters:
                                        try:
                                            if data[:4] != b'II*\x00':
                                                # Add TIFF header if missing
                                                tiff_header = b'II*\x00\x08\x00\x00\x00\x0e\x00\x00\x01\x03\x00\x01\x00\x00\x00' + \
                                                            width.to_bytes(4, 'little') + \
                                                            b'\x01\x03\x00\x01\x00\x00\x00' + \
                                                            height.to_bytes(4, 'little') + \
                                                            b'\x01\x12\x00\x03\x00\x00\x00\x01\x00\x01\x00\x00\x01\x17\x00\x04\x00\x00\x00\x01\x00\x00\x00J\x01\x1B\x00\x05\x00\x00\x00\x01\x00\x00\x00R\x01\x28\x00\x03\x00\x00\x00\x01\x00\x02\x00\x00'
                                                data = tiff_header + data
                                            
                                            if self.save_images_locally:
                                                final_path = (image_dir / img_filename).with_suffix('.tiff')
                                                with open(final_path, 'wb') as f:
                                                    f.write(data)
                                                image_data = str(final_path)
                                            else:
                                                image_data = base64.b64encode(data).decode('utf-8')
                                            success = True
                                            image_format = 'tiff'
                                        except Exception as e:
                                            logger.error(f"CCITT save error: {str(e)}")

                                    elif '/JPXDecode' in filters:
                                        # JPEG 2000
                                        try:
                                            if self.save_images_locally:
                                                final_path = (image_dir / img_filename).with_suffix('.jp2')
                                                with open(final_path, 'wb') as f:
                                                    f.write(data)
                                                image_data = str(final_path)
                                            else:
                                                image_data = base64.b64encode(data).decode('utf-8')
                                            success = True
                                            image_format = 'jpeg2000'
                                        except Exception as e:
                                            logger.error(f"JPEG2000 save error: {str(e)}")

                                    if success and image_data:
                                        image_info = {
                                            "format": image_format,
                                            "width": width,
                                            "height": height,
                                            "color_space": str(color_space),
                                            "bits_per_component": xobj.get('/BitsPerComponent', 1)
                                        }
                                        
                                        if self.save_images_locally:
                                            image_info["path"] = image_data
                                        else:
                                            image_info["data"] = image_data
                                            
                                        images.append(image_info)
                                    else:
                                        # Fallback: Save raw data
                                        if self.save_images_locally:
                                            final_path = (image_dir / img_filename).with_suffix('.bin')
                                            with open(final_path, 'wb') as f:
                                                f.write(data)
                                            logger.warning(f"Saved raw image data to {final_path}")
                                            images.append({
                                                "format": "bin",
                                                "width": width,
                                                "height": height,
                                                "color_space": str(color_space),
                                                "bits_per_component": xobj.get('/BitsPerComponent', 1),
                                                "path": str(final_path),
                                            })
                                        else:
                                            image_data = base64.b64encode(data).decode('utf-8')
                                            images.append({
                                                "format": "bin",
                                                "width": width,
                                                "height": height,
                                                "color_space": str(color_space),
                                                "bits_per_component": xobj.get('/BitsPerComponent', 1),
                                                "data": image_data
                                            })

                                except Exception as e:
                                    logger.error(f"Error processing image: {str(e)}")
        except Exception as e:
            logger.error(f"Image extraction error: {str(e)}")
        
        return images

    def _extract_links(self, page) -> List[str]:
        links = []
        if '/Annots' in page:
            try:
                for annot in page['/Annots']:
                    a = annot.get_object()
                    if '/A' in a and '/URI' in a['/A']:
                        links.append(a['/A']['/URI'])
            except Exception as e:
                print(f"Link error: {str(e)}")
        return links

    def _extract_metadata(self, pdf_path: Path, reader = None) -> PDFMetadata:
        # Import inside method to allow dependency to be optional 
        if reader is None:
            try:
                from pypdf import PdfReader
                reader = PdfReader(pdf_path)
            except ImportError:
                raise ImportError("pypdf is required for PDF processing. Install with 'pip install crawl4ai[pdf]'")

        meta = reader.metadata or {}
        created = self._parse_pdf_date(meta.get('/CreationDate', ''))
        modified = self._parse_pdf_date(meta.get('/ModDate', ''))
        
        return PDFMetadata(
            title=self._info_value_as_text(meta.get('/Title')),
            author=self._info_value_as_text(meta.get('/Author')),
            producer=self._info_value_as_text(meta.get('/Producer')),
            created=created,
            modified=modified,
            pages=len(reader.pages),
            encrypted=reader.is_encrypted,
            file_size=pdf_path.stat().st_size
        )

    @staticmethod
    def _info_value_as_text(value) -> Optional[str]:
        """Resolve a raw ``reader.metadata`` /Info value to a JSON-safe ``str``.

        ``reader.metadata.get('/...')`` can hand back non-JSON-native ``pypdf``
        objects: a ``TextStringObject`` (``str`` subclass), a
        ``ByteStringObject`` (``bytes`` subclass that ``str()`` decodes via a
        charset fallback), or an ``IndirectObject`` (an unresolved indirect
        reference). An ``IndirectObject`` can only be dereferenced while the
        ``PdfReader``'s underlying stream is open -- ``get_object()`` seeks that
        stream -- so this must be called from ``_extract_metadata`` inside the
        caller's ``with open(...)`` block, before the reader is released and the
        stream is closed. Resolving here (rather than later in the cache writer)
        keeps ``PDFMetadata``'s ``Optional[str]`` text fields honest to their
        declared type and guarantees the dict the cache writer receives is
        JSON-native. ``None`` (key absent) is passed through unchanged.
        Malformed indirect objects raise their original error so callers do not
        silently lose metadata or mistake a failed conversion for an absent
        field.
        """
        if value is None:
            return None
        from pypdf.generic import IndirectObject

        if isinstance(value, bytes):
            return value.decode("latin-1")
        if isinstance(value, IndirectObject):
            value = value.get_object()
            if value is None:
                return None
            if isinstance(value, bytes):
                return value.decode("latin-1")
        return str(value)

    def _parse_pdf_date(self, date_str: str) -> Optional[datetime]:
        try:
            match = re.match(r'D:(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})', date_str)
            if not match:
                return None
                
            return datetime(
                year=int(match[1]),
                month=int(match[2]),
                day=int(match[3]),
                hour=int(match[4]),
                minute=int(match[5]),
                second=int(match[6])
            )
        except:
            return None
