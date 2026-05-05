# Day 19 Lab Summary

- Flat RAG accuracy: 70.0%
- GraphRAG accuracy: 100.0%
- Average Flat RAG latency: 0.17 ms
- Average GraphRAG latency: 0.54 ms
- Average Flat RAG token estimate: 92.5
- Average GraphRAG token estimate: 54.4

## Flat RAG hallucination / failure cases fixed by GraphRAG
- Q4: Flat='Mountain View and led by CEO Sundar Pichai' vs Graph='Google' for question 'Which company is headquartered in Mountain View?'
- Q5: Flat='2015' vs Graph='Larry Page, Sergey Brin' for question 'Who co-founded Google?'
- Q10: Flat='OpenAI' vs Graph='Microsoft' for question 'Which company is connected to both ChatGPT and Azure?'
- Q14: Flat='Redmond' vs Graph='Microsoft' for question 'Which company is headquartered in Redmond?'
- Q15: Flat='2003' vs Graph='OpenAI' for question 'Name a company connected to Elon Musk and founded in 2015.'
- Q18: Flat='Menlo Park and led by Mark Zuckerberg' vs Graph='Meta' for question 'Which company is based in Menlo Park?'

## Notes
- This implementation uses a lightweight synthetic Tech Company Corpus because the original dataset was not present in the workspace.
- Flat RAG uses lexical retrieval over raw company descriptions.
- GraphRAG converts company facts into triples and performs 2-hop traversal before answering.