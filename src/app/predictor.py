QUESTION_TEMPLATES = [
    "Define {topic}.",
    "Explain {topic} with an example.",
    "Write a short note on {topic}.",
    "Describe the importance of {topic}.",
    "List the steps involved in {topic}."
]


def generate_questions_from_topics(topics, top_k: int = 10):
    questions = []
    for t in topics:
        clean_t = t.replace("_", " ")
        for tpl in QUESTION_TEMPLATES:
            questions.append(tpl.format(topic=clean_t))
            if len(questions) >= top_k:
                return questions
    return questions
