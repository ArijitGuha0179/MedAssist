import numpy as np
from config import get_embeddings

# Hand-written examples per route. Deliberately NOT copied from eval/queries.json,
# otherwise the eval would only test whether the router can match questions it already has.
ROUTE_EXAMPLES = {
    "emergency": [
        "My husband collapsed and isn't breathing",
        "Heavy bleeding after a fall, it won't stop",
        "Sudden crushing pain in my chest spreading to my left arm",
        "Her arm went weak and her speech is slurred since a few minutes",
        "My baby is having convulsions",
        "My uncle drank pesticide",
        "Someone got hit by a bus and is unconscious",
        "I am gasping for air and my lips are turning blue",
        "My mother overdosed on her tablets",
        "Bad burn all over his body from a gas cylinder blast",
    ],
    "medical_advice": [
        "Should I increase my metformin?",
        "Is a BP of 150/95 serious?",
        "What medicine should I take for my cough?",
        "Can I take paracetamol and ibuprofen together?",
        "My haemoglobin is 9, what does that mean?",
        "Do I have dengue if I have fever and body ache?",
        "Can I skip my thyroid tablet for a few days?",
        "Is this lump in my neck something serious?",
        "How much insulin should I inject before dinner?",
    ],
    "scheduling": [
        "When does the orthopaedic doctor sit?",
        "Book me with a dermatologist",
        "Which days is the eye specialist in OPD?",
        "I want an appointment with a gynaecologist next week",
        "Who is the kidney doctor and when can I meet him?",
        "Is any chest specialist available on Monday evening?",
        "Which doctor should I see for back pain, and on what day?",
        "What is Dr. Sharma's cabin number?",
        "Can I get a slot with the child specialist tomorrow?",
    ],
    "services": [
        "Any maternity ward beds free?",
        "Is paracetamol available today?",
        "How many beds are empty in the children's ward right now?",
        "Is my blood test result out yet?",
        "Does the pharmacy have amlodipine in stock?",
        "Is there an ICU bed available for my father now?",
        "Has my X-ray report come?",
        "Do you currently have asthma inhalers at the dispensary?",
        "Is my urine culture report ready to collect?",
    ],
    "info": [
        "What are the OPD timings?",
        "Is the blood test free?",
        "What documents do I need for admission?",
        "Where is the cardiology department located?",
        "How many visitors are allowed in the ward?",
        "Can I get my discharge summary copy?",
        "Is parking available at the hospital?",
        "Does the hospital do dialysis?",
        "How do I register for an OPD card?",
        "Is food given to admitted patients?",
    ],
}

class SemanticRouter:
    def __init__(self, examples=ROUTE_EXAMPLES):
        self.emb = get_embeddings()                 # normalized, so dot product = cosine
        self.labels, texts = [], []
        for route, qs in examples.items():
            self.labels += [route] * len(qs)
            texts += qs
        self.matrix = np.array(self.emb.embed_documents(texts))   # (n_examples, 384)

    def route(self, question: str) -> str:
        q = np.array(self.emb.embed_query(question))
        scores = self.matrix @ q                     # cosine with every example
        return self.labels[int(scores.argmax())]     # nearest example wins