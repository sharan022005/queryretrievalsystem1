"""
Document processing module for PDF, DOCX, and email files
Handles text extraction with proper formatting and structure preservation
"""

import fitz  # PyMuPDF
from docx import Document
import email
from email import policy
import os
import logging
from typing import Dict, Any
import asyncio
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Advanced document processor with support for multiple formats"""
    
    def __init__(self):
        self.supported_formats = {'.pdf', '.docx', '.eml', '.msg', '.txt'}
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    async def process_document(self, file_path: str) -> str:
        """
        Process document asynchronously based on file extension
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Extracted and cleaned text content
        """
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        logger.info(f"Processing {file_ext} document: {file_path}")
        
        # Process document in thread pool for better performance
        loop = asyncio.get_event_loop()
        
        if file_ext == '.pdf':
            text = await loop.run_in_executor(self.executor, self._process_pdf, file_path)
        elif file_ext == '.docx':
            text = await loop.run_in_executor(self.executor, self._process_docx, file_path)
        elif file_ext in ['.eml', '.msg']:
            text = await loop.run_in_executor(self.executor, self._process_email, file_path)
        elif file_ext == '.txt':
            text = await loop.run_in_executor(self.executor, self._process_text, file_path)
        else:
            raise ValueError(f"Unsupported format: {file_ext}")
        
        # Clean and normalize text
        cleaned_text = self._clean_text(text)
        logger.info(f"Extracted {len(cleaned_text)} characters from document")
        
        return cleaned_text
    
    def _process_pdf(self, file_path: str) -> str:
        """Extract text from PDF with structure preservation"""
        try:
            doc = fitz.open(file_path)
            text_parts = []
            
            for page_num in range(doc.page_count):
                page = doc[page_num]
                
                # Extract text with layout information
                blocks = page.get_text("dict")
                page_text = self._extract_structured_text(blocks)
                
                if page_text.strip():
                    text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
            
            doc.close()
            return "\n\n".join(text_parts)
            
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            raise Exception(f"PDF processing failed: {str(e)}")
    
    def _extract_structured_text(self, blocks: Dict[str, Any]) -> str:
        """Extract text while preserving document structure"""
        text_parts = []
        
        for block in blocks.get("blocks", []):
            if block.get("type") == 0:  # Text block
                block_text = []
                for line in block.get("lines", []):
                    line_text = []
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if text:
                            line_text.append(text)
                    if line_text:
                        block_text.append(" ".join(line_text))
                
                if block_text:
                    text_parts.append("\n".join(block_text))
        
        return "\n\n".join(text_parts)
    
    def _process_docx(self, file_path: str) -> str:
        """Extract text from DOCX with formatting preservation"""
        try:
            doc = Document(file_path)
            text_parts = []
            
            # Extract paragraphs
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    text_parts.append(text)
            
            # Extract tables
            for table in doc.tables:
                table_text = self._extract_table_text(table)
                if table_text:
                    text_parts.append(f"[TABLE]\n{table_text}\n[/TABLE]")
            
            return "\n\n".join(text_parts)
            
        except Exception as e:
            logger.error(f"Error processing DOCX: {e}")
            raise Exception(f"DOCX processing failed: {str(e)}")
    
    def _extract_table_text(self, table) -> str:
        """Extract text from DOCX table"""
        table_rows = []
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                row_cells.append(cell_text if cell_text else "")
            table_rows.append(" | ".join(row_cells))
        return "\n".join(table_rows)
    
    def _process_email(self, file_path: str) -> str:
        """Extract text from email files"""
        try:
            with open(file_path, 'rb') as f:
                msg = email.message_from_bytes(f.read(), policy=policy.default)
            
            text_parts = []
            
            # Extract headers
            headers = [
                f"Subject: {msg.get('Subject', 'N/A')}",
                f"From: {msg.get('From', 'N/A')}",
                f"To: {msg.get('To', 'N/A')}",
                f"Date: {msg.get('Date', 'N/A')}"
            ]
            text_parts.append("\n".join(headers))
            text_parts.append("=" * 50)
            
            # Extract body
            body_text = self._extract_email_body(msg)
            if body_text:
                text_parts.append(body_text)
            
            return "\n\n".join(text_parts)
            
        except Exception as e:
            logger.error(f"Error processing email: {e}")
            raise Exception(f"Email processing failed: {str(e)}")
    
    def _extract_email_body(self, msg) -> str:
        """Extract body text from email message"""
        body_parts = []
        
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    try:
                        content = part.get_content()
                        if content:
                            body_parts.append(content)
                    except:
                        continue
        else:
            if msg.get_content_type() == "text/plain":
                try:
                    content = msg.get_content()
                    if content:
                        body_parts.append(content)
                except:
                    pass
        
        return "\n\n".join(body_parts)
    
    def _process_text(self, file_path: str) -> str:
        """Process plain text files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        import re
        
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        # Remove special characters that might cause issues
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-$$$$\[\]\{\}\"\'\/\\\$\%\&\*\+\=\<\>\@\#\^\~\`\|]', '', text)
        
        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        return text.strip()
