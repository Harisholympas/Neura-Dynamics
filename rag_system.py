"""
RAG System - Main Module
"""

import os
from typing import List, Dict
from embeddings import EmbeddingGenerator, VectorDatabase
from llm import LocalLLM, RAGResponseGenerator, SimpleLLMFallback
from document_processor import DocumentProcessor, create_sample_documents
import numpy as np


class RAGSystem:
    
    
    def __init__(self, use_simple_llm: bool = False):
        """
        Initialize RAG system.
        
        Args:
            use_simple_llm: Use template-based LLM if True (for low-resource machines)
        """
        print("\n" + "="*80)
        print("INITIALIZING COMPLETE RAG SYSTEM ")
        print("="*80)
        
        # 1. Initialize embeddings
        print("\n1. Loading Embeddings Model...")
        self.embeddings = EmbeddingGenerator()
        
        # 2. Initialize vector database
        print("\n2. Initializing Vector Database...")
        self.vector_db = VectorDatabase(embedding_dim=384)
        
        # 3. Initialize LLM
        print("\n3. Loading Language Model...")
        if use_simple_llm:
            print("Using simple template-based LLM (lightweight)")
            self.llm = SimpleLLMFallback()
            self.use_simple_llm = True
        else:
            try:
                self.llm = LocalLLM(model_name="distilgpt2")
                self.use_simple_llm = False
            except Exception as e:
                print(f"⚠ Could not load DistilGPT2: {e}")
                print("Falling back to simple LLM...")
                self.llm = SimpleLLMFallback()
                self.use_simple_llm = True
        
        # 4. Initialize document processor
        print("\n4. Initializing Document Processor...")
        self.processor = DocumentProcessor(chunk_size=300, overlap=50)
        
        # 5. Initialize response generator
        print("\n5. Setting up Response Generator...")
        if not self.use_simple_llm:
            self.response_gen = RAGResponseGenerator(self.llm)
        
        # 6. Load documents
        print("\n6. Loading Documents...")
        self._load_and_index_documents()
        
        print("\n" + "="*80)
        print("✓ RAG SYSTEM READY!")
        print("="*80 + "\n")
    
    def _load_and_index_documents(self):
        """Load documents and build vector index."""
        # Check if sample documents exist
        if not os.path.exists("documents"):
            print("   No documents found, creating samples...")
            documents = create_sample_documents()
        else:
            print("   Loading documents from documents/...")
            documents = self.processor.load_documents("documents")
            if not documents:
                print("   No documents found, creating samples...")
                documents = create_sample_documents()
        
        # Process documents
        print("\n   Processing documents into chunks...")
        chunks = self.processor.process_documents(documents)
        
        # Generate embeddings
        print(f"\n   Generating embeddings for {len(chunks)} chunks...")
        chunk_texts = [chunk['content'] for chunk in chunks]
        embeddings = self.embeddings.embed_batch(chunk_texts, show_progress=True)
        
        # Build vector index
        print("\n   Building vector index...")
        metadata = [
            {
                'document': chunk['document'],
                'section': chunk['section'],
                'chunk_index': chunk['chunk_index']
            }
            for chunk in chunks
        ]
        self.vector_db.add_documents(embeddings, chunk_texts, metadata)
        
        print(f"\n✓ Indexed {len(chunks)} document chunks")
    
    def answer_question(self, question: str, k: int = 3) -> Dict:
        """
        Answer a question using RAG.
        
        Args:
            question: User's question
            k: Number of documents to retrieve
            
        Returns:
            Response with answer, confidence, sources
        """
        print(f"\n Question: {question}")
        print("-" * 80)
        
        # 1. Embed question
        print("⏳ Retrieving relevant documents...")
        question_embedding = self.embeddings.embed_text(question)
        
        # 2. Search vector database
        results = self.vector_db.search(question_embedding, k=k)
        
        # 3. Build context
        context = "\n\n".join(
            f"[{r['metadata']['document']} - {r['metadata']['section']}]\n{r['document']}"
            for r in results
        )
        
        # 4. Generate answer
        print(" Generating answer...")
        if self.use_simple_llm:
            response = self.llm.generate_answer(question, context, 
                                               [r['metadata'] for r in results])
        else:
            response = self.response_gen.generate_answer(question, context,
                                                        [r['metadata'] for r in results])
        
        # 5. Format and display
        self._display_response(response, results)
        
        return response
    
    def _display_response(self, response: Dict, retrieval_results: List[Dict]):
        """Display formatted response."""
        print("\n Answer:")
        print(response['answer'])
        
        print(f"\n Confidence: {response['confidence']}")
        print(f"✓ Grounded: {response['grounded']}")
        
        print(f"\n Sources:")
        for i, result in enumerate(retrieval_results, 1):
            meta = result['metadata']
            sim = result['similarity']
            print(f"   {i}. {meta['document']} - {meta['section']} (relevance: {sim:.2%})")
        
        print("-" * 80)


def run_interactive():
    """Run RAG system in interactive mode."""
    # Initialize
    system = RAGSystem()
    
    # Interactive loop
    print("\n" + "="*80)
    print("INTERACTIVE RAG Q&A")
    print("Type your questions (or 'quit' to exit)")
    print("="*80 + "\n")
    
    while True:
        question = input(" Question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n✓ Thank you for using RAG system!")
            break
        
        if not question:
            continue
        
        try:
            system.answer_question(question)
        except Exception as e:
            print(f" Error: {e}\n")


def run_demo():
    """Run demo with sample questions."""
    # Initialize
    system = RAGSystem()
    
    # Sample questions
    demo_questions = [
        "Can I return an item I bought 30 days ago?",
        "How long does shipping take?",
        "What happens if my item arrives damaged?",
        "Do you ship internationally?",
        "What is the restocking fee?",
    ]
    
    print("\n" + "="*80)
    print("DEMO - SAMPLE QUESTIONS")
    print("="*80)
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n[Question {i}/{len(demo_questions)}]")
        system.answer_question(question)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        run_interactive()
