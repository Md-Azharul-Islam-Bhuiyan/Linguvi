"""Custom test runner with Windows SelectorEventLoopPolicy and single asyncio loop."""

import sys
import os
import functools
import asyncio

print = functools.partial(print, flush=True)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

sys.path.insert(0, ".")

from tests.test_ai_detector import (
    test_unicode_normalization_homoglyphs_and_zwsp,
    test_conformal_mcp_calibration_and_asterisk_suppression,
    test_ai_detector_qualifying_prose_gate,
)
from tests.test_plagiarism import (
    test_robust_winnowing_fingerprinting,
    test_smith_waterman_local_alignment,
    test_deterministic_word_deduplication,
    test_plagiarism_engine_full_scan,
)
from tests.test_paraphraser_humanizer import (
    test_strict_freeze_words_preservation,
    test_nli_factual_gate_blocks_modality_and_number_drift,
    test_humanizer_positive_burstiness_lift,
    test_sub_50ms_contextual_thesaurus,
)
from tests.test_model_runtime import (
    test_runtime_registry_initialization_and_warmup,
    test_mock_backend_interfaces,
)
from tests.test_gateway import (
    test_gateway_health_and_models_endpoints,
    test_gateway_ingest_document,
    test_gateway_paraphrase_and_humanize,
    test_gateway_gdpr_cascading_deletion,
)
from tests.test_billing import (
    test_billing_plan_specifications,
    test_monthly_plan_token_deduction_and_exhaustion,
    test_yearly_unlimited_plan_never_exhausts,
    test_gateway_billing_endpoints,
)
from tests.test_plagiarism_resolver import (
    test_citation_and_empirical_anchor_extraction,
    test_plagiarism_resolver_deplagiarizes_verbatim_text,
    test_gateway_plagiarism_resolve_endpoint,
)


async def run_suite():
    print("==================================================================")
    print("RUNNING SECTION 12 CI/CD ACCEPTANCE GATES BENCHMARK SUITE")
    print("==================================================================")
    
    passed = 0
    failed = 0

    sync_tests = [
        ("AI Detector - Normalization (Homoglyphs & ZWSP)", test_unicode_normalization_homoglyphs_and_zwsp),
        ("AI Detector - Conformal MCP & Asterisk Rule (1-19%)", test_conformal_mcp_calibration_and_asterisk_suppression),
        ("Plagiarism - Robust Winnowing Fingerprinting", test_robust_winnowing_fingerprinting),
        ("Plagiarism - Smith-Waterman Local Alignment", test_smith_waterman_local_alignment),
        ("Plagiarism - Word-Level Deduplication & 5-Band Scoring", test_deterministic_word_deduplication),
        ("Billing - Plan Specifications ($0, $3.89/mo 50 tokens, $2/mo unlimited)", test_billing_plan_specifications),
        ("Billing - Monthly Plan 50 Token Limit & 1-Token Cut", test_monthly_plan_token_deduction_and_exhaustion),
        ("Billing - Yearly Plan Unlimited Tokens Never Exhausts", test_yearly_unlimited_plan_never_exhausts),
        ("Anti-Turnitin - Citation & Empirical Anchor Extraction", test_citation_and_empirical_anchor_extraction),
    ]

    for name, fn in sync_tests:
        print(f"[RUNNING] {name}...")
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            failed += 1

    async_tests = [
        ("Model Runtime - Registry Init, SHA-256 & Warmup", test_runtime_registry_initialization_and_warmup),
        ("Model Runtime - Custom Interfaces & Mock Backend", test_mock_backend_interfaces),
        ("AI Detector - Qualifying Prose Gate (>=300 words)", test_ai_detector_qualifying_prose_gate),
        ("Plagiarism - Full Hybrid Scan & Attribution", test_plagiarism_engine_full_scan),
        ("Paraphraser - 100% Freeze Words Preservation", test_strict_freeze_words_preservation),
        ("Factual Gate - NLI Modality & Number Parity", test_nli_factual_gate_blocks_modality_and_number_drift),
        ("Humanizer - Burstiness CV Lift & Cliché Removal", test_humanizer_positive_burstiness_lift),
        ("Thesaurus - Sub-50ms Contextual Synonyms", test_sub_50ms_contextual_thesaurus),
        ("Gateway - Health & /health/models Telemetry", test_gateway_health_and_models_endpoints),
        ("Gateway - Ingestion & Tiptap Node Projection", test_gateway_ingest_document),
        ("Gateway - Paraphrase & Humanize Endpoints", test_gateway_paraphrase_and_humanize),
        ("Gateway - GDPR Art. 17 Cascading Hard Deletion", test_gateway_gdpr_cascading_deletion),
        ("Gateway - Billing Plans, Usage & Subscription Endpoints", test_gateway_billing_endpoints),
        ("Anti-Turnitin - Plagiarism Resolver Drops Verbatim to 0%", test_plagiarism_resolver_deplagiarizes_verbatim_text),
        ("Gateway - Anti-Turnitin /v1/plagiarism/resolve Endpoint", test_gateway_plagiarism_resolve_endpoint),
    ]

    for name, fn in async_tests:
        print(f"[RUNNING ASYNC] {name}...")
        try:
            await fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            failed += 1

    print("==================================================================")
    print(f"TEST RESULTS: {passed} PASSED, {failed} FAILED (TOTAL {passed + failed})")
    print("==================================================================")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_suite())
