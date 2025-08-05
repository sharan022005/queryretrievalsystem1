import fitz  # PyMuPDF
from docx import Document
import email
from email import policy
import os
from typing import str

class DocumentParser:
    def __init__(self):
        self.supported_formats = ['.pdf', '.docx', '.eml', '.msg']
    
    def parse_document(self, file_path: str) -> str:
        """Parse document based on file extension"""
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext == '.pdf':
            return self._parse_pdf(file_path)
        elif file_ext == '.docx':
            return self._parse_docx(file_path)
        elif file_ext in ['.eml', '.msg']:
            return self._parse_email(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
    
    def _parse_pdf(self, file_path: str) -> str:
        """Extract text from PDF using PyMuPDF"""
        try:
            doc = fitz.open(file_path)
            text = ""
            
            for page_num in range(doc.page_count):
                page = doc[page_num]
                text += page.get_text()
                text += "\n\n"  # Add page separator
            
            doc.close()
            return text.strip()
            
        except Exception as e:
            raise Exception(f"Error parsing PDF: {str(e)}")
    
    def _parse_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = Document(file_path)
            text = ""
            
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"
            
            return text.strip()
            
        except Exception as e:
            raise Exception(f"Error parsing DOCX: {str(e)}")
    
    def _parse_email(self, file_path: str) -> str:
        """Extract text from email file"""
        try:
            with open(file_path, 'rb') as f:
                msg = email.message_from_bytes(f.read(), policy=policy.default)
            
            text = ""
            
            # Extract headers
            text += f"Subject: {msg.get('Subject', 'N/A')}\n"
            text += f"From: {msg.get('From', 'N/A')}\n"
            text += f"To: {msg.get('To', 'N/A')}\n"
            text += f"Date: {msg.get('Date', 'N/A')}\n\n"
            
            # Extract body
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        text += part.get_content()
            else:
                if msg.get_content_type() == "text/plain":
                    text += msg.get_content()
            
            return text.strip()
            
        except Exception as e:
            raise Exception(f"Error parsing email: {str(e)}")
