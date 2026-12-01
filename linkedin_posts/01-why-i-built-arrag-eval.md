# Can an Arabic RAG system find the passage it needs?

A fluent Arabic answer can hide a retrieval miss. The model might already know the answer, even if search never found a supporting passage.

I built ArRAG-Eval to see what happens before the answer. The open-source project pairs questions from the Arabic Reading Comprehension Dataset with a search over Arabic Wikipedia.

I run the same questions through three setups. One searches by meaning, one adds keyword matches, and one also breaks complex questions into smaller searches.

When an answer goes wrong, I can inspect what came back and check whether the passages actually support it.

What Arabic question would you use to stress-test retrieval?

[ArRAG-Eval on GitHub](https://github.com/OoFa99/ArRAG-Eval)

#ArabicNLP #RAG #InformationRetrieval

---

## النسخة بالمصري

الإجابة ممكن تبان صح… بس هل النظام لقى المقطع اللي بيدعمها؟

الـ model ممكن يجاوب من اللي اتعلمه قبل كده، حتى لو الـ retrieval مرجعش دليل. عشان كده عملت ArRAG-Eval، مشروع open source لتقييم الـ RAG بالعربي.

باخد نفس الأسئلة من Arabic Reading Comprehension Dataset، وبخلي الـ pipeline تدور على المقاطع اللي ممكن تجاوب عليها في Arabic Wikipedia قبل توليد الإجابة.

بجرب تلات طرق. أول طريقة، dense search، بتدور بالمعنى. التانية hybrid search، وبتضيف keyword matching. في التالتة بضيف query decomposition عشان النظام يدور على أجزاء السؤال المعقد كل جزء لوحده.

لما إجابة تطلع غلط، برجع للـ passages اللي ظهرت وبشوف هل فيها دليل يدعم الإجابة.

لو هتختبر الـ retrieval بالعربي، هتبدأ بأنهي سؤال؟

[المشروع على GitHub](https://github.com/OoFa99/ArRAG-Eval)

#ArabicNLP #RAG #InformationRetrieval
