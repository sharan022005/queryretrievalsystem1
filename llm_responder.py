"""
LLM Response Generation with GPT-4
Handles contextual answer generation with explainability
"""

from openai import OpenAI
from typing import List, Dict, Any, Optional
import logging
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor

from config import settings
from retrieval_system import RetrievalResult

logger = logging.getLogger(__name__)

class LLMResponder:
    """Advanced LLM responder with context-aware answer generation"""
    
    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    async def generate_answer(
        self, 
        question: str, 
        context_chunks: List[str], 
        document_type: str = "policy"
    ) -> str:
        """
        Generate contextual answer using GPT-4
        
        Args:
            question: User's natural language question
            context_chunks: Relevant document chunks
            document_type: Type of document (policy, contract, etc.)
            
        Returns:
            Detailed, contextual answer
        """
        logger.info(f"Generating answer for question: {question[:50]}...")
        
        # Prepare context and prompt
        context = self._prepare_context(context_chunks)
        prompt = self._create_prompt(question, context, document_type)
        
        try:
            # Generate response asynchronously
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                self.executor,
                lambda: self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": self._get_system_prompt(document_type)
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=settings.TEMPERATURE,
                    max_tokens=settings.MAX_TOKENS,
                    top_p=0.9,
                    frequency_penalty=0.1,
                    presence_penalty=0.1
                )
            )
            
            answer = response.choices[0].message.content.strip()
            
            # Post-process answer for consistency
            processed_answer = self._post_process_answer(answer, question)
            
            logger.info(f"Generated answer of {len(processed_answer)} characters")
            return processed_answer
            
        except Exception as e:
            logger.error(f"Error generating LLM response: {e}")
            return f"I apologize, but I encountered an error while processing your question: {question}. Please try rephrasing your question or contact support."
    
    def _get_system_prompt(self, document_type: str) -> str:
        """Get system prompt based on document type"""
        base_prompt = """You are an expert document analyst specializing in {document_type} documents. Your role is to provide accurate, detailed, and helpful answers based on the provided document context.

INSTRUCTIONS:
1. Answer questions accurately based ONLY on the provided context
2. Provide specific details including conditions, limitations, and requirements
3. Quote relevant clauses or sections when applicable
4. If information is not available in the context, clearly state this
5. Use clear, professional language appropriate for the domain
6. Structure your response logically with key points highlighted
7. Include specific timeframes, amounts, or percentages when mentioned
8. Explain any technical terms or conditions clearly

RESPONSE GUIDELINES:
- Be comprehensive but concise
- Focus on practical implications
- Highlight important conditions or exceptions
- Use bullet points for multiple conditions when appropriate
- Maintain professional tone throughout"""
        
        return base_prompt.format(document_type=document_type)
    
    def _prepare_context(self, context_chunks: List[str]) -> str:
        """Prepare context from retrieved chunks"""
        if not context_chunks:
            return "No relevant context found in the document."
        
        context_parts = []
        for i, chunk in enumerate(context_chunks[:5]):  # Limit to top 5 chunks
            context_parts.append(f"CONTEXT SECTION {i+1}:\n{chunk}\n")
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, question: str, context: str, document_type: str) -> str:
        """Create comprehensive prompt for LLM"""
        prompt = f"""DOCUMENT CONTEXT:
{context}

QUESTION: {question}

Please provide a detailed answer based on the document context above. Focus on:
1. Direct answer to the question
2. Specific conditions or requirements
3. Any limitations or exceptions
4. Relevant timeframes or amounts
5. Practical implications for the user

If the information is not available in the provided context, please state this clearly.

ANSWER:"""
        
        return prompt
    
    def _post_process_answer(self, answer: str, question: str) -> str:
        """Post-process generated answer for consistency and quality"""
        # Remove any unwanted prefixes or suffixes
        answer = answer.strip()
        
        # Ensure answer starts appropriately
        if not answer:
            return f"I couldn't find specific information about '{question}' in the provided document context."
        
        # Clean up formatting
        lines = answer.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                cleaned_lines.append(line)
        
        # Rejoin with proper spacing
        processed_answer = '\n\n'.join(cleaned_lines)
        
        # Ensure reasonable length
        if len(processed_answer) > 2000:
            # Truncate while preserving sentence structure
            sentences = processed_answer.split('. ')
            truncated = []
            current_length = 0
            
            for sentence in sentences:
                if current_length + len(sentence) > 1800:
                    break
                truncated.append(sentence)
                current_length += len(sentence)
            
            processed_answer = '. '.join(truncated)
            if not processed_answer.endswith('.'):
                processed_answer += '.'
        
        return processed_answer
    
    async def batch_generate_answers(
        self, 
        questions: List[str], 
        context_chunks_list: List[List[str]], 
        document_type: str = "policy"
    ) -> List[str]:
        """Generate answers for multiple questions in parallel"""
        tasks = []
        
        for question, context_chunks in zip(questions, context_chunks_list):
            task = self.generate_answer(question, context_chunks, document_type)
            tasks.append(task)
        
        answers = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any exceptions
        processed_answers = []
        for i, answer in enumerate(answers):
            if isinstance(answer, Exception):
                logger.error(f"Error generating answer for question {i}: {answer}")
                processed_answers.append(f"Error processing question: {questions[i]}")
            else:
                processed_answers.append(answer)
        
        return processed_answers
