
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.ranking.hybrid_matcher import load_config


class TextSimilarity:

    def __init__(self):

        settings = load_config()["tfidf"]

        self.vectorizer = TfidfVectorizer(
            sublinear_tf=settings["sublinear_tf"],
            ngram_range=tuple(settings["ngram_range"]),
            stop_words=settings["stop_words"],
        )

        self.is_fitted = False

    def fit(self, documents: list[str]):

        self.vectorizer.fit(documents)
        self.is_fitted = True

        return self

    def similarity(
        self,
        resume_text: str,
        job_text: str,
    ) -> float:

        if not self.is_fitted:
            raise RuntimeError(
                "Vectorizer must be fitted first"
            )

        if not resume_text.strip() or not job_text.strip():
            return 0.0

        vectors = self.vectorizer.transform(
            [resume_text, job_text]
        )

        score = cosine_similarity(
            vectors[0:1],
            vectors[1:2],
        )[0, 0]

        return float(max(0.0, min(1.0, score)))
