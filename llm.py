
"Local LLM Module"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict
import json


class LocalLLM:
    
    
    def __init__(self, model_name: str = "distilgpt2"):
        
        print(f"\nLoading local LLM: {model_name}...")
        print("This is completely free and runs locally  ")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f" Model loaded successfully\n")
    
    def generate(self, prompt: str, max_length: int = 200, 
                temperature: float = 0.7) -> str:
       
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=0.95,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Return only the new text (not the prompt)
        return generated_text[len(prompt):].strip()


class RAGResponseGenerator:
   
    
    def __init__(self, llm: LocalLLM):
        """Initialize with local LLM."""
        self.llm = llm
    
    def generate_answer(self, question: str, context: str, 
                       sources: List[dict]) -> Dict:
       
        # Build prompt
        prompt = self._build_prompt(question, context, sources)
        
        # Generate answer using local LLM
        answer_text = self.llm.generate(
            prompt,
            max_length=150,
            temperature=0.3  # Lower temperature for consistency
        )
        
        # Extract confidence from generated text
        confidence = self._extract_confidence(answer_text)
        
        # Check if answer is grounded
        is_grounded = self._check_grounding(answer_text, context)
        
        return {
            "answer": answer_text.strip(),
            "confidence": confidence,
            "grounded": is_grounded,
            "sources": sources,
            "answer_length": len(answer_text.split())
        }
    
    def _build_prompt(self, question: str, context: str, sources: List[dict]) -> str:
        """Build prompt for RAG answer generation."""
        source_list = "\n".join(
            f"- {s['document']}: {s['section']}"
            for s in sources if 'document' in s
        )
        
        return f"""Answer this question using ONLY the provided context.

Question: {question}

Context:
{context}

Sources:
{source_list}

Answer (be concise and cite sources):"""
    
    def _extract_confidence(self, text: str) -> str:
        """Extract confidence level from generated text."""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['certainly', 'definitely', 'clearly', 'obviously']):
            return "HIGH"
        elif any(word in text_lower for word in ['probably', 'likely', 'seems', 'appears']):
            return "MEDIUM"
        else:
            return "MEDIUM"  # Default
    
    def _check_grounding(self, answer: str, context: str) -> bool:
        """Check if answer is grounded in context."""
        # Simple check: does answer contain words from context?
        context_words = set(context.lower().split())
        answer_words = set(answer.lower().split())
        
        overlap = len(answer_words & context_words)
        answer_length = len(answer_words)
        
        # If 30%+ of answer words are in context, it's grounded
        return (overlap / max(answer_length, 1)) > 0.3


class SimpleLLMFallback:
    """
    Simple fallback LLM for when resources are limited.
    Uses template-based generation instead of neural model.
    """
    
    def __init__(self):
        """Initialize fallback LLM."""
        self.templates = {
            "yes": "Yes, according to the provided information, {key}.",
            "no": "No, the provided information does not {action}.",
            "maybe": "Based on the provided context, {action} appears to {condition}.",
            "not_found": "I don't have information about {topic} in the provided documents.",
        }
    
    def generate_answer(self, question: str, context: str, 
                       sources: List[dict]) -> Dict:
        """
        Generate answer using templates.
        Useful when running on low-resource machines.
        """
        # Simple heuristic: if context is long and relevant, answer is likely
        context_relevance = len(context) > 100
        has_sources = len(sources) > 0
        
        if context_relevance and has_sources:
            answer = f"Based on the provided documentation: {context[:200]}..."
            confidence = "MEDIUM"
        else:
            answer = f"The information about '{question}' is not covered in the provided documents."
            confidence = "LOW"
        
        return {
            "answer": answer,
            "confidence": confidence,
            "grounded": context_relevance,
            "sources": sources,
            "answer_length": len(answer.split())
        }
