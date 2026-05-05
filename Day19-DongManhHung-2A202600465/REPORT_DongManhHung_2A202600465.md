# LAB DAY 19 - BAO CAO NOP BAI

## Thong tin sinh vien
- Ho va ten: Dong Manh Hung
- MSSV: 2A202600465
- Bai lab: Day 19 - Xay dung he thong GraphRAG voi Tech Company Corpus

## Muc tieu bai lam
Bai lam xay dung mot pipeline GraphRAG nhe bang NetworkX de minh hoa day du quy trinh: trich xuat tri thuc, tao knowledge graph, truy van 2-hop va so sanh voi Flat RAG.

## Cong nghe su dung
- Python 3.10
- NetworkX de xay dung va duyet do thi tri thuc
- Pandas de tong hop ket qua benchmark
- Pillow de tao anh do thi phuc vu deliverable

## Huong tiep can
1. Tao mot bo du lieu Tech Company Corpus dang JSON gom cac cong ty cong nghe, CEO, nha dong sang lap, san pham, doi tac va tru so.
2. Chuyen du lieu thanh cac triples dang (subject, relation, object).
3. Dung NetworkX de xay dung knowledge graph tu cac triples.
4. Xay dung Flat RAG baseline bang truy hoi lexical tren mo ta van ban goc.
5. Xay dung GraphRAG bang cach:
   - nhan cau hoi
   - xac dinh entity chinh
   - duyet do thi trong pham vi 2-hop
   - tong hop evidence va sinh cau tra loi
6. Chay 20 cau benchmark de so sanh hai he thong.

## Ket qua benchmark
- Do chinh xac Flat RAG: 70.0%
- Do chinh xac GraphRAG: 100.0%
- Thoi gian trung binh Flat RAG: 0.08 ms
- Thoi gian trung binh GraphRAG: 0.24 ms
- Uoc luong token trung binh Flat RAG: 92.5
- Uoc luong token trung binh GraphRAG: 54.4

## Cac truong hop GraphRAG tot hon Flat RAG
- Câu 4: Flat RAG trả lời 'Mountain View and led by CEO Sundar Pichai', trong khi GraphRAG trả lời đúng là 'Google'.
- Câu 5: Flat RAG trả lời '2015', trong khi GraphRAG trả lời đúng là 'Larry Page, Sergey Brin'.
- Câu 10: Flat RAG trả lời 'OpenAI', trong khi GraphRAG trả lời đúng là 'Microsoft'.
- Câu 14: Flat RAG trả lời 'Redmond', trong khi GraphRAG trả lời đúng là 'Microsoft'.
- Câu 15: Flat RAG trả lời '2003', trong khi GraphRAG trả lời đúng là 'OpenAI'.
- Câu 18: Flat RAG trả lời 'Menlo Park and led by Mark Zuckerberg', trong khi GraphRAG trả lời đúng là 'Meta'.

## Nhan xet
- Flat RAG de bi sai khi cau hoi can lien ket nhieu manh thong tin nhu quan he doi tac, san pham, hoac thong tin can suy luan qua nhieu node.
- GraphRAG hoi dap tot hon trong cac bai toan can multi-hop reasoning vi tri thuc da duoc cau truc hoa thanh graph.
- NetworkX phu hop cho prototype va bai lab vi nhe, de cai dat, khong can van hanh them graph database nhu Neo4j.

## Deliverables
- main.py: ma nguon chinh
- outputs/knowledge_graph.png: anh chup do thi tri thuc
- outputs/benchmark_results.csv: bang so sanh 20 cau hoi benchmark
- outputs/report.md: bao cao tom tat bang tieng Anh

## Ghi chu
Bo du lieu Tech Company Corpus goc khong co san trong workspace tai thoi diem lam bai, vi vay bai nop nay su dung mot bo du lieu tong hop nho de demo day du pipeline GraphRAG end-to-end theo dung yeu cau de bai.
