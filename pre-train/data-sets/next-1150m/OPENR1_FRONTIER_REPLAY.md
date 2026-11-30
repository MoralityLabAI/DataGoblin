# OpenR1 frontier reserve
A five-worker audit of the pinned OpenR1-Math-220k default/train split (93,733 problems; 10 parquet objects). Candidate ceiling 90M positions, with a 65M per-source ceiling. Hold non-allowlisted source labels, known benchmark markers, MCQ, truncated/incomplete reasoning, judge-only passes and duplicates. For each normalized task choose the shortest complete 512–12,288-token generation with an upstream Math Verify true flag, and retain only the original source pointer and hashes. An upstream final-answer match is not a proof of each reasoning step. 
Deduplicate against the 3,749 earlier roots and 12,258 expansion roots, plus new cross-worker roots and exact texts. Private history, semantic overlap and eval admission remain separate. The Apache-2.0 dataset metadata is not a per-question rights determination. No training changes. 
After the candidate manifest is persisted, reproduce a bounded smoke or full review-only stage using:
```sh
python audit_openr1_frontier.py replay --index openr1-frontier-index --out /data/openr1-review --max-documents 12
```
Omit the document cap for a full candidate-only replay. Actual candidate yield is unknown until CI completes.
