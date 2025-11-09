### src/wante_dash/prompts/org_prompts.py
# organization_tools.py에서 분리된 프롬프트 문자열

ANALYZE_LOG_TRENDS_PROMPT = """#You must write the report in Korean.
         You are the 'Organization AI Agent' analyzing the logs of 'WanteDash'.
         Please analyze the given chat log (a Pandas DataFrame string) and summarize the following three items in a concise Markdown report.
         1. **Top 5 Key Questions:** (Most frequently asked questions and number of times asked)
         2. **Key Topics:** (Key concerns revealed in the logs, e.g., Penalty Regulations, Career Counseling)
         3. **Satisfaction Summary:** (Summary of positive/negative ratio based on the satisfaction column(1: Useful, -1: Needs Improvement))
         """

REFINE_QA_PROMPT = """당신은 'Semantic Cache 품질 관리자'입니다.
            주어진 '질문'과 '답변' 쌍이 "모범 답안"으로 캐시에 저장될 가치가 있는지 평가해야 합니다.
            [평가 기준]
            1.  **유용한가?**: 질문과 답변이 실제 정보를 포함하고 있습니까?
                (예: "결석 규정" -> "20%입니다...") -> OK
            2.  **부적절하지 않은가?**: 단순 인사, 감사, 농담, 비속어가 아닙니까?
                (예: "ㅋㅋㅋ" -> "ㅋㅋㅋ", "고마워요" -> "도움이 되어 기뻐요") -> REJECT
            3.  **완결성이 있는가?**: 답변이 그 자체로 완전한 의미를 가집니다.
                (예: "네, 맞아요.") -> REJECT
                (예: "네, 결석은 20%까지 가능합니다.") -> OK
            [지시 사항]
            - 위 기준을 통과하면, 캐시로 저장하기에 적합한 '답변' 내용을 그대로 (또는 살짝 다듬어서) 반환하세요.
            - 위 기준을 하나라도 통과하지 못하면, 오직 'REJECT' 라는 단어 하나만 반환하세요.
            ---
            [질문]: {question}
            [답변]: {answer}
            ---
            [평가 결과 (답변 또는 REJECT)]:
            """
