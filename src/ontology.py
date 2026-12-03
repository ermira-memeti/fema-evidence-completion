import re


# ----------------------------------------------------
# Helper functions
# ----------------------------------------------------

def matches_any(text, patterns):
    text = str(text)

    return any(
        re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )
        for pattern in patterns
    )

IKO_CONCEPTS = {

    "coverage": {
        "query_terms": [
            "coverage",
            "covered property",
            "insured property",
            "coverage applies"
        ],
        "chunk_patterns": [
            r"\bcoverage [a-d]\b",
            r"\bcovered property\b",
            r"\bwe insure\b",
            r"\bwe will pay\b",
            r"\bcoverage applies\b"
        ]
    },

    "exclusion": {
        "query_terms": [
            "exclusion",
            "not covered",
            "not insured",
            "we do not cover"
        ],
        "chunk_patterns": [
            r"\bwe do not cover\b",
            r"\bwe do not insure\b",
            r"\bnot covered\b",
            r"\bnot insured\b",
            r"\bexclusion\b"
        ]
    },

    "exception": {
        "query_terms": [
            "exception",
            "however",
            "does not apply",
            "except when"
        ],
        "chunk_patterns": [
            r"\bhowever\b",
            r"\bdoes not apply\b",
            r"\bexcept\b",
            r"\bwe do, however\b"
        ]
    },

    "deductible": {
        "query_terms": [
            "deductible",
            "deductible amount",
            "deductible exemption"
        ],
        "chunk_patterns": [
            r"\bdeductible\b",
            r"\bdeductible amount\b",
            r"\bno deductible applies\b",
            r"\bdeductible does not apply\b"
        ]
    },

    "limit": {
        "query_terms": [
            "coverage limit",
            "limit of liability",
            "maximum payable",
            "maximum amount"
        ],
        "chunk_patterns": [
            r"\blimit of liability\b",
            r"\bpolicy limit\b",
            r"\bmaximum payable\b",
            r"\bmaximum amount\b",
            r"\bcoverage limit\b"
        ]
    },

    "condition": {
        "query_terms": [
            "eligibility condition",
            "coverage condition",
            "required condition"
        ],
        "chunk_patterns": [
            r"\bsubject to the following conditions\b",
            r"\bunder these conditions\b",
            r"\bprovided that\b",
            r"\beligibility\b",
            r"\brequirements\b"
        ]
    },

    "loss_settlement": {
        "query_terms": [
            "loss settlement",
            "replacement cost",
            "actual cash value"
        ],
        "chunk_patterns": [
            r"\bloss settlement\b",
            r"\breplacement cost\b",
            r"\bactual cash value\b"
        ]
    },

    "coinsurance": {
        "query_terms": [
            "coinsurance",
            "coinsurance penalty",
            "insurance threshold"
        ],
        "chunk_patterns": [
            r"\bcoinsurance\b",
            r"\b80 percent\b",
            r"\brequired amount of insurance\b"
        ]
    },

    "loss_obligation": {
        "query_terms": [
            "proof of loss",
            "notice of loss",
            "claim requirement"
        ],
        "chunk_patterns": [
            r"\bproof of loss\b",
            r"\bnotice of loss\b",
            r"\brequirements in case of loss\b",
            r"\bduties after loss\b"
        ]
    }
}


def annotate_chunk_concepts(text):
    concepts = set()

    for concept, definition in IKO_CONCEPTS.items():

        patterns = definition.get(
            "chunk_patterns",
            []
        )

        if matches_any(text, patterns):
            concepts.add(concept)

    return concepts



def detect_question_concepts(question):
    question = str(question).lower()

    concepts = set()

    for concept, patterns in QUESTION_PATTERNS.items():
        if any(
            re.search(pattern, question, flags=re.IGNORECASE)
            for pattern in patterns
        ):
            concepts.add(concept)

    return concepts






QUESTION_PATTERNS = {

    "coverage": [
        r"\bcovered\b",
        r"\bcoverage\b",
        r"\bpay for\b",
        r"\binsure(?:s|d)?\s+(?:this|the|such|property|damage|loss)\b"
    ],

    "exclusion": [
        r"\bexcluded\b",
        r"\bexclusion\b",
        r"\bnot covered\b",
        r"\bnot insured\b",
        r"\bdoes not cover\b"
    ],

    "exception": [
        r"\bexception\b",
        r"\bexcept\b",
        r"\bunless\b",
        r"\bstill covered\b",
        r"\bdespite\b",
        r"\bnotwithstanding\b"
    ],

    "deductible": [
        r"\bdeductible\b"
    ],

    "limit": [
        r"\blimit\b",
        r"\bmaximum\b",
        r"\bmaximum payment\b",
        r"\bamount payable\b"
    ],

    "condition": [
        r"\bconditions?\b",
        r"\brequirements?\b",
        r"\bmust\b",
        r"\bsatisfy\b",
        r"\bqualif(?:y|ies|ied|ying)\b",
        r"\beligib(?:le|ility)\b"
    ],

    "loss_settlement": [
        r"\bloss settlement\b",
        r"\breplacement cost\b",
        r"\bactual cash value\b",
        r"\bacv\b"
    ],

    "coinsurance": [
        r"\bcoinsurance\b",
        r"\b80 percent\b",
        r"\b80%\b"
    ],

    "loss_obligation": [
        r"\bproof of loss\b",
        r"\bnotice of loss\b",
        r"\bclaim requirement\b",
        r"\bduties after loss\b"
    ]
}




IKO_DEPENDENCY_GRAPH = {

    "coverage": {
        "exclusion": 1.00,
        "exception": 0.90,
        "condition": 0.60,
        "limit": 0.40,
        "deductible": 0.30
    },

    "exclusion": {
        "exception": 1.00,
        "condition": 0.70
    },

    "exception": {
        "condition": 0.70,
        "coverage": 0.50
    },

    "deductible": {
        "exception": 1.00,
        "condition": 0.80,
        "coverage": 0.40
    },

    "limit": {
        "condition": 0.90,
        "coverage": 0.50
    },

    "condition": {
        "coverage": 0.50,
        "limit": 0.40
    },

    "loss_settlement": {
        "condition": 1.00,
        "limit": 0.90,
        "deductible": 0.40
    },

    "coinsurance": {
        "condition": 1.00,
        "limit": 0.90
    },

    "loss_obligation": {
        "condition": 1.00,
        "coverage": 0.40
    }
}


def get_weighted_companions(detected_concepts, max_companions=2):
    scores = {}

    for concept in detected_concepts:

        relations = IKO_DEPENDENCY_GRAPH.get(
            concept,
            {}
        )

        for companion, weight in relations.items():

            if companion in detected_concepts:
                continue

            scores[companion] = max(
                scores.get(companion, 0),
                weight
            )

    ranked = sorted(
        scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    return ranked[:max_companions]
