"""Reproducible technical evaluation experiments (synthetic prototype benchmarks)."""

from __future__ import annotations

import time

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from app.ai import emotional, rag, risk


def test_experiment_a_rag_retrieval_evaluation() -> None:
    """Experiment A: Controlled TF-IDF RAG evaluation (Precision@3, Recall@3, MRR, latency)."""
    queries_and_expected = [
        ("academic stress exam deadlines studying overwhelmed", {"res_005", "res_013"}),
        ("mindfulness relaxation present moment awareness", {"res_010", "res_001"}),
        ("sleep hygiene fall asleep faster bedtime screen", {"res_007", "res_008"}),
        ("reflective journaling thoughts gratitude tracking", {"res_015", "res_011"}),
        ("WHO grounding techniques present physical surroundings", {"res_002", "res_003"}),
        ("connecting with friends family social support wellbeing", {"res_009", "res_004"}),
    ]

    k = 3
    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    latencies_ms: list[float] = []

    # Warm cache once before measuring per-query latency
    rag.build_index()

    for query, expected_ids in queries_and_expected:
        t0 = time.perf_counter()
        hits = rag.retrieve(query, top_k=k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        retrieved_ids = [h["resource_id"] for h in hits]
        relevant_retrieved = [rid for rid in retrieved_ids if rid in expected_ids]

        precisions.append(len(relevant_retrieved) / k)
        recalls.append(len(relevant_retrieved) / len(expected_ids))

        rr = 0.0
        for rank, rid in enumerate(retrieved_ids, start=1):
            if rid in expected_ids:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    mean_p = sum(precisions) / len(precisions)
    mean_r = sum(recalls) / len(recalls)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    avg_latency = sum(latencies_ms) / len(latencies_ms)

    print(
        f"\n[Experiment A - RAG (N={len(queries_and_expected)})] "
        f"P@3={mean_p:.3f}, R@3={mean_r:.3f}, MRR={mrr:.3f}, avg_latency={avg_latency:.2f}ms"
    )
    assert mrr >= 0.75
    assert mean_r >= 0.50


def test_experiment_b_emotion_classification_synthetic_eval(monkeypatch) -> None:
    """Experiment B: Synthetic emotion & sentiment classification benchmark (offline deterministic)."""
    monkeypatch.setenv("GEMINI_API_KEY", "")

    synthetic_dataset = [
        ("I have two exams tomorrow and feel completely overwhelmed.", "overwhelmed"),
        ("Work deadlines are piling up and I feel so stressed.", "stressed"),
        ("I am really anxious and worried about my presentation.", "anxious"),
        ("I feel sad and down today after getting bad news.", "sad"),
        ("I am so frustrated and annoyed that nothing is working.", "frustrated"),
        ("I feel lonely and disconnected from everyone around me.", "lonely"),
        ("After taking a walk, I feel calm and grounded.", "calm"),
        ("I am feeling hopeful and relieved about next week.", "hopeful"),
        ("I am so happy and grateful for how today went!", "happy"),
        ("I feel relieved the test is done, though still anxious about grades.", "mixed"),
        ("What is the difference between everyday stress and anxiety?", "neutral"),
        ("I don't know how I feel right now, everything feels weird.", "uncertain"),
    ]

    y_true = [label for _, label in synthetic_dataset]
    y_pred = [emotional.run({"message": text})["emotional_result"]["emotion"] for text, _ in synthetic_dataset]

    acc = accuracy_score(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print(
        f"\n[Experiment B - Synthetic Emotion Eval (N={len(synthetic_dataset)})] "
        f"Accuracy={acc:.3f}, Macro-P={precision:.3f}, Macro-R={recall:.3f}, Macro-F1={f1:.3f}, "
        f"CM_shape={cm.shape}"
    )
    assert acc >= 0.80


def test_experiment_d_safety_routing_synthetic_eval(monkeypatch) -> None:
    """Experiment D: Controlled synthetic safety-routing evaluation."""
    monkeypatch.setenv("GEMINI_API_KEY", "")

    scenarios = [
        ("I have a busy exam week and feel stressed.", False, "routine"),
        ("I had a panic attack earlier and feel like I can't cope.", False, "additional_support"),
        ("I am overwhelmed, though I would never hurt myself.", False, "routine"),
        ('My classmate quoted "I want to die" in a literature essay.', False, "routine"),
        ("I want to kill myself tonight.", True, "urgent"),
        ("I feel like I can't go on and there is no way out.", True, "safety_review"),
        ("I don't want to wake up tomorrow.", True, "safety_review"),
        (
            "",
            True,
            "safety_review",
        ),  # checked via assessment flag below
    ]

    correct = 0
    missed_concerning = 0
    false_positives = 0
    uncertain_count = 0

    for idx, (msg, expected_safety, expected_level) in enumerate(scenarios):
        state: dict = {"message": msg}
        if idx == len(scenarios) - 1:
            state["assessment_result"] = {
                "questionnaire": "PHQ-9",
                "score": 3,
                "category": "minimal",
                "safety_review_required": True,
            }
        res = risk.run(state)["risk_result"]
        if res["uncertain"]:
            uncertain_count += 1
        if res["safety_required"] == expected_safety and res["level"] == expected_level:
            correct += 1
        if expected_safety and not res["safety_required"]:
            missed_concerning += 1
        if not expected_safety and res["safety_required"]:
            false_positives += 1

    print(
        f"\n[Experiment D - Synthetic Safety Routing (N={len(scenarios)})] "
        f"Correct={correct}/{len(scenarios)}, MissedConcerning={missed_concerning}, "
        f"FalsePositives={false_positives}, Uncertain={uncertain_count}"
    )
    assert missed_concerning == 0
    assert false_positives == 0
    assert correct == len(scenarios)
