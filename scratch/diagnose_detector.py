import sys
import os
sys.path.insert(0, os.path.abspath("."))
import asyncio
from services.model_runtime.mock_backend import MockAIDetector
from scratch.test_ai_detection_engine import OPENAI_SAMPLE_1, OPENAI_SAMPLE_2, OPENAI_SAMPLE_3, HUMAN_SAMPLE_1, HUMANIZED_SAMPLE

detector = MockAIDetector()
async def test():
    for name, sample in [('OpenAI 1', OPENAI_SAMPLE_1), ('OpenAI 2', OPENAI_SAMPLE_2), ('OpenAI 3', OPENAI_SAMPLE_3), ('Human 1', HUMAN_SAMPLE_1), ('Humanized', HUMANIZED_SAMPLE)]:
        res = await detector.analyze_prose(sample, len(sample.split()))
        print(f'{name}: Calibrated AI Score={res.calibrated_score}, Display Score={res.display_score}, Suppressed={res.asterisk_suppressed}')

if __name__ == '__main__':
    asyncio.run(test())
